//! Retain native control headers and case labels, parsing only the Kuma bodies.
use super::*;

impl Parser {
    pub(super) fn cpp_range_for(&mut self) -> Result<Option<Node>, KumaError> {
        if !matches!(
            self.next(1),
            "auto"
                | "const"
                | "volatile"
                | "int"
                | "long"
                | "ll"
                | "i64"
                | "std"
                | "unsigned"
                | "size_t"
                | "char"
                | "bool"
        ) {
            return Ok(None);
        }
        let mut stack = Vec::new();
        let mut colon = false;
        let mut end = self.position + 1;
        while let Some(token) = self.tokens.get(end) {
            if stack.is_empty()
                && (token.text == "{" || matches!(token.kind.as_str(), "NEWLINE" | "EOF"))
            {
                break;
            }
            match token.text.as_str() {
                ":" if stack.is_empty() => colon = true,
                ";" if stack.is_empty() => return Ok(None),
                "(" => stack.push(")"),
                "[" => stack.push("]"),
                ")" | "]" if stack.pop() != Some(token.text.as_str()) => return Ok(None),
                _ => {}
            }
            end += 1;
        }
        if !colon || !stack.is_empty() || end <= self.position + 2 {
            return Ok(None);
        }
        let start = self.current().clone();
        let first = self.peek(1).clone();
        let header = self.cpp_range(&first, self.at(end - 1));
        self.position = end;
        let body = self.block(&start)?;
        Ok(Some(
            Node::new("cpp_for", start)
                .with_value(format!("({header})"))
                .with("body", body)
                .with("m11_header", header)
                .with("m11_header_token", first),
        ))
    }

    pub(super) fn native_control_condition(&mut self) -> Result<Node, KumaError> {
        if self.text() != "(" {
            let previous = self.chain_comparisons;
            self.chain_comparisons = true;
            let result = self.control_condition_base();
            self.chain_comparisons = previous;
            return result;
        }
        // In if (cond) ++x; the tight prefix operator belongs to the
        // statement. Leave unspaced postfix conditions and possible macro
        // expansions to the ordinary expression parser.
        if self.prefix_statement_follows_condition() {
            return self.primary();
        }
        self.control_condition_base()
    }

    fn prefix_statement_follows_condition(&self) -> bool {
        let (Some(names), Some(layout)) = (self.native_names(), self.native_layout()) else {
            return false;
        };
        let Some(&close) = layout.pairs.get(&self.position) else {
            return false;
        };
        let Some([closing, op, ident, end]) = self.tokens.get(close..close + 4) else {
            return false;
        };
        names.preprocessing.prefix_body_preprocessing_known
            && matches!(op.text.as_str(), "++" | "--")
            && ident.kind == "IDENT"
            && end.text == ";"
            && closing.line == op.line
            && Self::joined(op, ident)
            && ident.line == end.line
            && op.column > closing.end_column()
            && !matches!(
                ident.text.as_str(),
                "break" | "continue" | "return" | "co_return" | "throw"
            )
            && !is_bare_call(&ident.text)
            && !names.bare_functions.contains(&ident.text)
            && !names.preprocessing.object_macro_names.contains(&ident.text)
    }

    /// A declaration in if, while or either half of switch can shadow
    /// input. Undo speculative template splits on every exit.
    pub(super) fn native_condition_binding(&mut self, first: Option<usize>) -> Option<Token> {
        let open = self.position + 1;
        if self.at(open).text != "(" {
            return None;
        }
        let close = *self.native_layout()?.pairs.get(&open)?;
        let mark = self.mark();
        self.position = first.unwrap_or(open + 1);
        let result = self.probe_condition_binding(close);
        self.restore(mark);
        result
    }

    fn probe_condition_binding(&mut self, close: usize) -> Option<Token> {
        self.newlines();
        if self.current().kind != "IDENT" {
            return None;
        }
        let native = matches!(
            self.text(),
            "auto"
                | "const"
                | "volatile"
                | "bool"
                | "char"
                | "short"
                | "int"
                | "long"
                | "float"
                | "double"
                | "signed"
                | "unsigned"
                | "__int128"
        );
        let annotation = self.cpp_type_name().ok()?;
        self.newlines();
        if self.position >= close || self.current().kind != "IDENT" {
            return None;
        }
        let name = self.take();
        self.newlines();
        if self.position >= close || !matches!(self.text(), "=" | "{") {
            return None;
        }
        // T * x or T & x might be an expression when T is unqualified.
        (native || !annotation.contains(['*', '&'])).then_some(name)
    }

    pub(super) fn native_cpp_switch(&mut self) -> Result<Option<Node>, KumaError> {
        let open = self.position + 1;
        let Some(layout) = self.native_layout() else {
            return Ok(None);
        };
        let Some(&close) = layout.pairs.get(&open) else {
            return Ok(None);
        };
        let brace = self.skip_lines(close + 1);
        let Some(&end) = layout.pairs.get(&brace) else {
            return Ok(None);
        };
        if self.at(open).text != "("
            || self.at(brace).text != "{"
            || !self.native_body_needs_lowering(brace + 1, end)
        {
            return Ok(None);
        }
        let shadows = self
            .native_names()
            .is_some_and(|n| n.preprocessing.simple_input_binding_safe)
            && (self
                .native_condition_binding(None)
                .is_some_and(|t| t.text == "input")
                || self
                    .switch_condition_start(open, close)
                    .and_then(|first| self.native_condition_binding(Some(first)))
                    .is_some_and(|t| t.text == "input"));
        let start = self.take();
        let last = self.cpp_group()?;
        let header = self.cpp_range(&start, &last);
        self.native_switch_depth += 1;
        if shadows {
            self.native_inputs.push(true);
        }
        let body = self.block(&start);
        if shadows {
            self.native_inputs.pop();
        }
        self.native_switch_depth -= 1;
        Ok(Some(
            Node::new("cpp_switch_native", start)
                .with_value(header)
                .with("body", body?),
        ))
    }

    fn switch_condition_start(&self, open: usize, close: usize) -> Option<usize> {
        let pairs = &self.native_layout()?.pairs;
        let mut index = open + 1;
        while index < close {
            match self.at(index).text.as_str() {
                "(" | "[" | "{" => index = pairs.get(&index).copied().unwrap_or(index),
                ";" => return Some(index + 1),
                _ => {}
            }
            index += 1;
        }
        None
    }

    pub(super) fn native_case_label(&mut self, start: Token) -> Result<Node, KumaError> {
        let label = self.take();
        let colon = if label.text == "default" {
            self.newlines();
            self.expect(":")?
        } else {
            let mut pending = 0usize;
            loop {
                let token = self.take();
                match token.text.as_str() {
                    "(" | "[" | "{" => {
                        let close = self
                            .native_layout()
                            .and_then(|layout| layout.pairs.get(&(self.position - 1)));
                        let Some(&end) = close else {
                            return Err(KumaError::new(
                                "C++ の case ラベル内の括弧が閉じられていません",
                                token,
                            )
                            .with_code("KUMA_CPP"));
                        };
                        self.position = end + 1;
                    }
                    "?" => pending += 1,
                    ":" if pending == 0 => break token,
                    ":" => pending -= 1,
                    _ if token.kind == "EOF"
                        || matches!(token.text.as_str(), ";" | "}" | "case" | "default") =>
                    {
                        return Err(KumaError::new("C++ の case ラベルには : が必要です", token)
                            .with_code("KUMA_CPP"));
                    }
                    _ => {}
                }
            }
        };
        let spelling = self.cpp_range(&start, &colon);
        Ok(Node::new("cpp_stmt", start).with_value(spelling))
    }

    pub(super) fn native_cpp_control(&mut self) -> Result<Node, KumaError> {
        let start = self.take();
        let constexpr = start.text == "if" && self.accept("constexpr");
        if self.text() != "(" {
            let message = if constexpr {
                "if constexpr には条件の括弧が必要です"
            } else {
                "if のC++初期化式には条件の括弧が必要です"
            };
            return Err(KumaError::new(message, start).with_code("KUMA_CPP"));
        }
        let closing = self.cpp_group()?;
        let header = self.cpp_range(&start, &closing);
        let body = self.block(&start)?;
        if start.text == "while" {
            return Ok(Node::new("cpp_loop", start)
                .with_value(header)
                .with("body", body));
        }
        let after = self.position;
        self.newlines();
        let otherwise = if self.text() == "else" && self.current().indent >= start.indent {
            if self.current().indent != start.indent {
                return Err(self
                    .err("else は対応する if と同じ段に置いてください")
                    .with_code("KUMA_LAYOUT"));
            }
            let alternative = self.take();
            if self.text() == "if" {
                vec![self.statement(true, &[])?]
            } else {
                self.block(&alternative)?
            }
        } else {
            self.position = after;
            vec![]
        };
        Ok(Node::new("cpp_if_native", start)
            .with_value(header)
            .with("body", body)
            .with("else", otherwise))
    }
}
