//! Deciding when a statement can be kept verbatim inside a parsed C++ body.
use super::*;

fn continuation(before: &str, after: &str) -> bool {
    matches!(
        before,
        "=" | "+="
            | "-="
            | "*="
            | "/="
            | "%="
            | "**="
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | "<<"
            | ">>"
            | "&&"
            | "||"
            | "&"
            | "|"
            | "^"
            | ","
            | "."
            | "->"
            | "::"
            | "?"
            | ":"
    ) || matches!(
        after,
        "<<" | ">>"
            | "&&"
            | "||"
            | "."
            | "->"
            | "::"
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | ","
            | "?"
            | ":"
            | "="
    )
}
fn has_chain(node: &Node) -> bool {
    node.kind == "compare_chain" || node.children.iter().any(has_chain)
}
fn expression_ends(t: &Token) -> bool {
    matches!(
        t.kind.as_str(),
        "IDENT" | "NUMBER" | "STRING" | "CPP_LITERAL"
    ) || matches!(t.text.as_str(), ")" | "]" | "}" | "++" | "--")
}
fn slice_member(visible: &[&Token]) -> bool {
    let tokens: Vec<_> = visible
        .iter()
        .copied()
        .filter(|t| t.kind != "NEWLINE")
        .collect();
    if tokens.len() < 7
        || tokens[0].kind != "IDENT"
        || !matches!(tokens[1].text.as_str(), "+=" | "-=")
        || tokens[2].kind != "IDENT"
        || tokens[3].text != "["
        || tokens[tokens.len() - 3].text != "]"
        || tokens[tokens.len() - 2].text != "."
        || !matches!(tokens.last().unwrap().text.as_str(), "size" | "empty")
    {
        return false;
    }
    let mut colons = 0;
    for part in tokens[4..tokens.len() - 3].split(|t| matches!(t.text.as_str(), ":" | "::")) {
        let number = |t: &Token| t.kind == "NUMBER" && t.text.bytes().all(|b| b.is_ascii_digit());
        match part {
            [] => {}
            [t] if t.kind == "IDENT" || number(t) => {}
            [sign, t] if matches!(sign.text.as_str(), "+" | "-") && number(t) => {}
            _ => return false,
        }
        colons += 1;
    }
    (2..=3).contains(&colons)
}

impl Parser {
    fn native_line_end(&self) -> Option<usize> {
        let layout = self.native_layout()?;
        let mut cursor = self.position;
        while cursor < self.tokens.len() {
            let token = self.at(cursor);
            if token.kind == "NEWLINE" {
                let next = self.skip_lines(cursor);
                if cursor == self.position
                    || !continuation(&self.at(cursor - 1).text, &self.at(next).text)
                {
                    return Some(cursor);
                }
                cursor = next;
                continue;
            }
            match token.text.as_str() {
                ";" | "}" => return Some(cursor),
                ")" | "]" => return None,
                "(" | "[" | "{" => cursor = *layout.pairs.get(&cursor)? + 1,
                _ if token.kind == "EOF" => return Some(cursor),
                _ => cursor += 1,
            }
        }
        None
    }
    pub(super) fn native_statement(&mut self) -> Result<Option<Node>, KumaError> {
        let begin = self.position;
        let start = self.current().clone();
        if self.stock_matrix
            && start.text == "set_mod"
            && self.next(1) == "<"
            && (self.native_main_entry_depth > 0
                || (self.lambda_depth == 0 && self.native_depth == 0))
        {
            return Ok(None);
        }
        if matches!(
            self.text(),
            "if" | "else"
                | "while"
                | "for"
                | "rep"
                | "fn"
                | "struct"
                | "template"
                | "namespace"
                | "class"
                | "using"
                | "typedef"
                | "enum"
        ) || start.text == "return"
            && (self.native_bare_name(self.next(1)) || matches!(self.next(2), "." | "->" | "::"))
        {
            return Ok(None);
        }
        let Some(end) = self.native_line_end().filter(|&e| e > begin) else {
            return Ok(None);
        };
        if self
            .native_layout()
            .is_some_and(|l| l.lambdas.range(begin..end).next().is_some())
        {
            if let Some(mut island) = self.native_sections(begin, end, true)? {
                if let Some(Value::List(sections)) = island.extra.get_mut("sections") {
                    sections.push(Value::Tuple(vec![
                        "raw".into(),
                        ";".into(),
                        self.at(end).clone().into(),
                    ]));
                }
                self.position = end;
                return Ok(Some(island));
            }
        }
        let Some(layout) = self.native_layout() else {
            return Ok(None);
        };
        let visible: Vec<_> = (begin..end)
            .filter(|i| !layout.opaque.contains(i))
            .map(|i| self.at(i))
            .collect();
        let words: Vec<_> = visible.iter().map(|t| t.text.as_str()).collect();
        let Some(&last) = words.last() else {
            return Ok(None);
        };
        if words.iter().enumerate().any(|(i, &s)| {
            matches!(s, ":=" | "=>" | ".." | "**" | "**=" | "input")
                || s == "[" && (i == 0 || matches!(words[i - 1], "=" | "(" | "," | "return"))
        }) || is_bare_call(&start.text) && words.get(1) != Some(&"(")
        {
            return Ok(None);
        }
        let terminated = self.at(end).text == ";";
        let next_semicolon = self.at(self.skip_lines(end)).text == ";";
        let projection = words.windows(2).any(|w| w == ["projection", "="]);
        let native_macro = words.windows(2).any(|w| {
            matches!(w[0], "sort" | "sorted" | "stable_sort")
                && w[1] == "("
                && self.native_names().is_some_and(|n| {
                    n.preprocessing.macro_names.contains(w[0])
                        || n.preprocessing.object_macro_names.contains(w[0])
                })
        });
        if !(native_macro || next_semicolon && projection)
            && (words.windows(2).any(|w| {
                matches!(w[0], "." | "->")
                    && matches!(
                        w[1],
                        "sum"
                            | "map"
                            | "filter"
                            | "sort"
                            | "sorted"
                            | "reverse"
                            | "reduce"
                            | "len"
                            | "any"
                            | "all"
                            | "some"
                            | "every"
                            | "reversed"
                    )
            }) || self
                .ordering_call_needs_lowering(&self.tokens[begin..end].iter().collect::<Vec<_>>()))
        {
            return Ok(None);
        }
        if words
            .windows(3)
            .any(|w| w[0] == "." && matches!(w[1], "enumerate" | "zip") && w[2] == "(")
        {
            return Ok(None);
        }
        let entry = self.native_main_entry_depth > 0;
        let stable = !native_macro && words.windows(3).any(|w| w == [".", "stable_sort", "("]);
        if stable && entry && terminated {
            return Ok(None);
        }
        if !next_semicolon {
            let edit = (entry || self.native_in_main)
                && !matches!(words[0], "++" | "--")
                && words.windows(3).any(|w| {
                    w[0] == "."
                        && matches!(
                            w[1],
                            "insert_at"
                                | "erase_at"
                                | "erase_range"
                                | "pop_at"
                                | "emplace_at"
                                | "insert_range"
                        )
                        && w[2] == "("
                })
                && !words.windows(2).any(|w| {
                    w[0] == ")"
                        && (names::ASSIGNMENTS.contains(&w[1]) || matches!(w[1], "++" | "--"))
                });
            let named = (entry || self.lambda_depth > 0)
                && !native_macro
                && (words[0] == "stable_sort"
                    || matches!(words[0], "sort" | "sorted")
                        && (projection || words.iter().filter(|&&w| w == ",").count() >= 2));
            if stable || named || edit {
                return Ok(None);
            }
        }
        let assignment = start.kind == "IDENT" && words.get(1) == Some(&"=");
        let chain = (start.text == "return" && self.chain_comparisons
            || assignment && !terminated && (entry || self.chain_comparisons))
            && words
                .iter()
                .filter(|&&t| matches!(t, "<" | ">" | "<=" | ">="))
                .count()
                >= 2;
        let partial = words.len() >= 2
            && words[words.len() - 2..]
                .iter()
                .any(|&t| matches!(t, "." | "->" | "::"));
        if !terminated
            && !partial
            && (!expression_ends(self.at(end - 1))
                || matches!(last, "return" | "co_return" | "throw" | "else"))
        {
            return Ok(None);
        }
        if slice_member(&visible)
            || !terminated
                && words.len() >= 6
                && start.kind == "IDENT"
                && words[1] == "."
                && matches!(words[2], "add_assign" | "sub_assign" | "sort_by")
                && words[3] == "("
                && last == ")"
        {
            return Ok(None);
        }
        let modint = self.chain_comparisons
            && (start.text == "return" || assignment)
            && !next_semicolon
            && words.contains(&"modint");
        let matrix =
            entry && !next_semicolon && words.starts_with(&["matrix", "<"]) && words.contains(&"=");
        let implicit = !terminated
            && !self.native_layout_headers.is_empty()
            && self.native_names().is_some_and(|n| {
                !n.has_native_main && n.preprocessing.stock_ac_header_line.is_some()
            })
            && matches!(self.at(end).kind.as_str(), "EOF" | "NEWLINE")
            && words.len() >= 4
            && last == ")";
        let mut raw = self.cpp_range(&start, self.at(end - 1));
        raw.push(';');
        let bare = !terminated && end == begin + 1 && start.kind == "IDENT";
        let mut node = Node::new("cpp_stmt", start)
            .with_value(raw)
            .with("bare_identifier", bare);
        if implicit {
            node = node.with("implicit_call_end", self.at(end - 1).clone());
        }
        if chain || modint {
            let mark = self.mark();
            let saved = self.chain_comparisons;
            self.chain_comparisons = true;
            let trial = self.statement_inner(true, &[]);
            self.chain_comparisons = saved;
            if let Ok(value) = trial {
                if matches!(value.kind.as_str(), "return" | "assign") {
                    if chain && has_chain(&value) {
                        return Ok(Some(value));
                    }
                    if modint && self.position == end {
                        node = node.with("kuma_fixed_modint_statement_candidate", value);
                    }
                }
            }
            self.restore(mark);
        }
        if matrix {
            let mark = self.mark();
            if let Ok(Some(value)) = self.cpp_declaration() {
                if value.extra.contains_key("kuma_matrix_type_token") && self.position == end {
                    node = node.with("kuma_matrix_declaration", value);
                }
            }
            self.restore(mark);
        }
        self.position = end;
        Ok(Some(node))
    }
}
