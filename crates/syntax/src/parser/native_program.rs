//! Explicitly selected legacy mixed syntax. Native C++ v2 regions do not
//! enter these rules. Keep the lexical classification and the parse separate.
use super::*;
use crate::{
    code_mask, cpp_include_operand, logical_cpp_directive,
    mask::{is_alnum, is_space},
};

fn directive(token: Token, local: bool) -> Result<Node, KumaError> {
    let logical = logical_cpp_directive(&token.text);
    let masked = code_mask(&logical, Default::default()).text;
    let head = masked
        .strip_prefix('#')
        .unwrap_or("")
        .trim_start_matches(is_space)
        .split(|c| c != '_' && !is_alnum(c))
        .next()
        .unwrap_or_default();
    let conditional = matches!(
        head,
        "if" | "ifdef" | "ifndef" | "elif" | "elifdef" | "elifndef" | "else" | "endif"
    );
    if local && !conditional {
        return Err(KumaError::new(
            "C++指令はトップレベルに置いてください（条件付き指令は例外）",
            token,
        )
        .with_code("KUMA_CPP"));
    }
    let physical = token
        .text
        .strip_prefix('#')
        .unwrap_or("")
        .trim_start_matches(is_space);
    if !conditional
        && cpp_include_operand(&logical).is_none()
        && !["define", "undef", "pragma"].iter().any(|kw| {
            physical
                .strip_prefix(kw)
                .is_some_and(|s| s.starts_with(is_space))
        })
    {
        return Err(
            KumaError::new("未対応のC++プリプロセッサ指令です", token).with_code("KUMA_CPP")
        );
    }
    Ok(Node::spelled("cpp_directive", token))
}

fn binds_input(node: &Node) -> bool {
    node.value.as_str() == Some("input") || node.children.iter().any(binds_input)
}

impl Parser {
    pub(super) fn native_block(&mut self, header: &Token) -> Result<Vec<Node>, KumaError> {
        let look = self.skip_lines(self.position);
        let layout = self.current().kind == "NEWLINE" && self.at(look).text != "{";
        let parameter = self
            .native_names()
            .is_some_and(|n| n.input_parameter_bodies.contains(&look));
        self.native_inputs.push(parameter);
        self.native_depth += 1;
        if layout {
            self.native_layout_headers.push(header.indent);
        }
        let result = if self.current().kind != "NEWLINE" && self.text() != "{" {
            self.statement(true, &[]).map(|s| vec![s])
        } else {
            self.block_base(header)
        };
        if layout {
            self.native_layout_headers.pop();
        }
        self.native_depth -= 1;
        self.native_inputs.pop();
        result
    }

    pub(super) fn reject_ambiguous_local_input(&self) -> Result<(), KumaError> {
        if self.text() == "input"
            && self.next(1) != "<"
            && self.native_inputs.contains(&true)
            && self
                .native_names()
                .is_some_and(|n| n.preprocessing.local_input_tracking_safe)
        {
            return Err(self.err("見える範囲に input という変数があり入力呼び出しと区別できません。変数名を変更してください")
                .with_code("KUMA_CPP").with_hint("標準入力を読む場合は input<i64> など型を指定してください"));
        }
        Ok(())
    }

    pub(super) fn mixed_statement(&mut self) -> Result<Node, KumaError> {
        let mut node = self.read_mixed_statement()?;
        if matches!(node.kind.as_str(), "assign" | "return")
            && self.chain_comparisons
            && self.at(self.skip_lines(self.position)).text != ";"
        {
            node.extra
                .insert("kuma_fixed_modint_without_semicolon".into(), true.into());
        }
        if (node.kind == "declare"
            && node
                .value
                .as_list()
                .is_some_and(|v| v.iter().any(|s| s.as_str() == Some("input"))))
            || node.extra.get("local_input_declaration") == Some(&Value::Bool(true))
        {
            if let Some(scope) = self.native_inputs.last_mut() {
                *scope = true;
            }
        }
        Ok(node)
    }

    fn read_mixed_statement(&mut self) -> Result<Node, KumaError> {
        let start = self.current().clone();
        let top = self.native_depth == 0;
        if self.record_depth > 0 {
            return self.statement_inner(true, &[]);
        }
        if start.text == "switch" {
            if let Some(node) = self.native_cpp_switch()? {
                return Ok(node);
            }
        }
        if self.native_switch_depth > 0 {
            match self.text() {
                "case" | "default" => return self.native_case_label(start),
                "{" => {
                    return Ok(Node::new("cpp_case_block", start.clone())
                        .with("body", self.block(&start)?))
                }
                "[" if self.next(1) == "[" => {
                    let mut last = None;
                    while self.text() == "[" && self.next(1) == "[" {
                        let Some(&close) = self
                            .native_layout()
                            .and_then(|l| l.pairs.get(&self.position))
                        else {
                            break;
                        };
                        last = Some(close);
                        self.position = self.skip_lines(close + 1);
                    }
                    if let Some(close) = last {
                        if matches!(self.text(), "case" | "default") {
                            return self.native_case_label(start);
                        }
                        if self.accept(";") {
                            let raw = self.cpp_range(&start, self.at(self.position - 1));
                            return Ok(Node::new("cpp_stmt", start).with_value(raw));
                        }
                        let raw = self.cpp_range(&start, self.at(close));
                        return Ok(Node::new("cpp_attributed_stmt", start)
                            .with_value(raw)
                            .with_children(vec![self.statement(true, &[])?]));
                    }
                }
                _ => {}
            }
        }
        match start.text.as_str() {
            "ref" => {
                let mark = self.mark();
                if let Some(pattern) = self.reference_pattern(&[":="])? {
                    self.restore(mark);
                    let mut node = self.statement_inner(true, &[])?;
                    node.kind = "cpp_ref_declare".into();
                    return Ok(node.with("local_input_declaration", binds_input(&pattern)));
                }
            }
            "main" if top && self.next(1) == ":" => {
                self.native_main_entry_depth += 1;
                let result = self.main_entry(start);
                self.native_main_entry_depth -= 1;
                return result;
            }
            "try" => return self.native_try(),
            "catch" => return Err(self.err("対応する try がありません").with_code("KUMA_CPP")),
            "throw" => {
                if let Some(node) = self.native_statement()? {
                    return Ok(node);
                }
                self.take();
                let values = if self.at_end() {
                    vec![]
                } else {
                    vec![self.rhs(false)?]
                };
                self.end_statement(&[])?;
                return Ok(Node::new("cpp_throw", start).with_children(values));
            }
            "if" | "while" => {
                let binding = self.native_condition_binding(None);
                let native = binding.is_some()
                    || start.text == "if" && (self.next(1) == "constexpr" || self.if_initializer());
                if native {
                    let shadow = binding.is_some_and(|t| t.text == "input")
                        && self
                            .native_names()
                            .is_some_and(|n| n.preprocessing.simple_input_binding_safe);
                    if shadow {
                        self.native_inputs.push(true);
                    }
                    let node = self.native_cpp_control();
                    if shadow {
                        self.native_inputs.pop();
                    }
                    return node;
                }
            }
            _ => {}
        }
        if start.kind == "CPP_DIRECTIVE" {
            return directive(self.take(), !top);
        }
        if !top
            && start.text == "struct"
            && self.peek(1).kind == "IDENT"
            && self.peek(2).kind == "IDENT"
        {
            let mark = self.mark();
            self.position += 3;
            if self.text() == "{" {
                self.cpp_group()?;
            }
            if self.text() == ";"
                && !self.tokens[mark.0..self.position]
                    .iter()
                    .any(|t| matches!(t.text.as_str(), ":=" | "=>" | ".."))
            {
                let end = self.take();
                let raw = self.cpp_range(&start, &end);
                return Ok(Node::new("cpp_stmt", start).with_value(raw));
            }
            self.restore(mark);
        }
        if self.starts_raw_declaration() {
            return self.raw_declaration();
        }
        let record = start.text == "struct"
            && self.peek(2).kind == "NEWLINE"
            && self.peek(3).indent > start.indent;
        let named = start.text == "fn"
            || start.text == "def"
                && self.peek(1).kind == "IDENT"
                && self.next(2) == "("
                && self
                    .closing_paren(self.position + 2)
                    .is_some_and(|i| self.at(self.skip_lines(i + 1)).text == "->");
        let stock = top && self.template_loop_body(self.position, true);
        if top
            && !record
            && !stock
            && !named
            && !matches!(self.text(), "if" | "while" | "for" | "rep")
        {
            if let Some(node) = self.native_definition()? {
                return Ok(node);
            }
        }
        if self.next(1) == "("
            && (start.text == "rep" || stock || self.template_loop_body(self.position, false))
        {
            self.take();
            let open = self.position;
            let last = self.cpp_group()?;
            let header = self.cpp_range(&start, &last);
            let count = self.multiline_count(&start, open);
            let body = self.block(&start).map_err(|error| match count {
                Some(index) if error.code == "KUMA_LAYOUT" => {
                    Self::rep_count_hint(error, self.at(index))
                }
                _ => error,
            })?;
            return Ok(Node::new("cpp_loop", start)
                .with_value(header)
                .with("body", body));
        }
        if !top {
            if matches!(self.text(), "read" | "write") && self.mixed_io() {
                return self.statement_inner(true, &[]);
            }
            if let Some(node) = self.parenthesized_println_slice()? {
                return Ok(node);
            }
            if let Some(node) = self.bare_native_call()? {
                return Ok(node);
            }
            if let Some(node) = self.native_statement()? {
                return Ok(node);
            }
        }
        if start.text == "for" {
            return self.mixed_for(start);
        }
        if !named
            && !is_bare_call(&start.text)
            && !matches!(
                self.text(),
                "if" | "while" | "rep" | "return" | "break" | "continue" | "else" | "struct"
            )
            && start.kind == "IDENT"
            && !matches!(self.next(1), ":=" | "," | "=>")
        {
            if let Some(node) = self.cpp_declaration()? {
                return Ok(node);
            }
        }
        let mut result = self.statement_inner(true, &[])?;
        if result.kind == "exprstmt" && self.text() != ";" {
            if let Some(method) = result.children.first_mut().filter(|n| {
                n.kind == "method"
                    && n.value.as_str() == Some("sort_by")
                    && n.children.first().is_some_and(|c| c.kind == "name")
            }) {
                method
                    .extra
                    .insert("kuma_sort_by_statement".into(), true.into());
            }
        }
        Ok(result)
    }

    // Anchor a missing-body diagnostic to a count accidentally written
    // on the next line after the comma, not the subsequent statement.
    fn multiline_count(&self, header: &Token, open: usize) -> Option<usize> {
        let body = self.at(self.skip_lines(self.position));
        if header.text != "rep"
            || self.at(open + 1).kind != "IDENT"
            || body.text == "{"
            || body.kind != "EOF" && body.text != "}" && body.indent > header.indent
        {
            return None;
        }
        let comma = self.skip_lines(open + 2);
        let count = self.skip_lines(comma + 1);
        (self.at(comma).text == ","
            && count < self.position - 1
            && self.at(count).line > self.at(comma).line)
            .then_some(count)
    }

    fn if_initializer(&self) -> bool {
        if self.next(1) != "(" {
            return false;
        }
        let mut depth = 0;
        for t in &self.tokens[self.position + 1..] {
            match t.text.as_str() {
                "(" => depth += 1,
                ")" if depth <= 1 => return false,
                ")" => depth -= 1,
                ";" if depth == 1 => return true,
                _ => {}
            }
        }
        false
    }
    fn mixed_io(&self) -> bool {
        let operand = self.peek(1);
        let write = self.text() == "write";
        if write
            && (matches!(operand.kind.as_str(), "STRING" | "CHAR" | "NUMBER")
                || operand.text == "f"
                    && matches!(self.peek(2).kind.as_str(), "STRING" | "CHAR")
                    && Self::joined(operand, self.peek(2)))
        {
            return true;
        }
        if operand.kind != "IDENT"
            && !(write && matches!(operand.text.as_str(), "+" | "-" | "!" | "~" | "*" | "&"))
        {
            return false;
        }
        let mut i = self.position + 2;
        while !matches!(self.at(i).kind.as_str(), "NEWLINE" | "EOF")
            && !matches!(self.at(i).text.as_str(), ";" | "}")
        {
            i += 1;
        }
        self.at(self.skip_lines(i)).text != ";"
    }

    fn mixed_for(&mut self, start: Token) -> Result<Node, KumaError> {
        if self.has_reference_loop(&[self.position]) {
            let shadow = self.tokens[self.position + 1..]
                .iter()
                .take_while(|t| !matches!(t.text.as_str(), "in" | ":"))
                .any(|t| t.text == "input");
            self.native_inputs.push(shadow);
            let result = self.statement_inner(true, &[]);
            self.native_inputs.pop();
            return result;
        }
        if self.next(1) != "(" {
            if let Some(node) = self.cpp_range_for()? {
                return Ok(node);
            }
            return self.statement_inner(true, &[]);
        }
        let open = self.position + 1;
        if let Some(&end) = self.native_layout().and_then(|l| l.pairs.get(&open)) {
            if self.at(end + 1).text == "in"
                && !self.tokens[open + 1..end]
                    .iter()
                    .any(|t| matches!(t.text.as_str(), ";" | ":"))
            {
                return self.statement_inner(true, &[]);
            }
        }
        self.take();
        let close = self.cpp_group()?;
        let raw = self.cpp_range(self.at(open), &close);
        let end = (open + 1..self.position - 1)
            .find(|&i| matches!(self.at(i).text.as_str(), "=" | ";" | ":"))
            .unwrap_or(self.position - 1);
        let words: Vec<_> = self.tokens[open + 1..end]
            .iter()
            .filter(|t| t.kind != "NEWLINE")
            .map(|t| t.text.as_str())
            .collect();
        let bases = [
            "auto", "bool", "char", "short", "int", "long", "float", "double", "signed", "unsigned",
        ];
        let shadow = self.cpp_structured_binding_binds_input(open + 1, end)
            || self
                .native_names()
                .is_some_and(|n| n.preprocessing.simple_input_binding_safe)
                && words.split_last().is_some_and(|(last, prefix)| {
                    *last == "input"
                        && prefix.iter().any(|t| bases.contains(t))
                        && prefix.iter().all(|t| {
                            bases.contains(t)
                                || matches!(*t, "const" | "volatile" | "*" | "&" | "&&")
                        })
                });
        if shadow {
            self.native_inputs.push(true);
        }
        let result = self.block(&start);
        if shadow {
            self.native_inputs.pop();
        }
        Ok(Node::new("cpp_for", start)
            .with_value(raw)
            .with("body", result?))
    }
}
