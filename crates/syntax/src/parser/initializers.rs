//! C++ member initializers and constructor arguments. All speculative parses
//! restore the external cursor, group depth and any split template delimiters.

use super::*;
use crate::native_bodies::{
    captureless_field_closure, explicit_expression, inferred_field_safe, MemberRange,
};

fn cpp_builtin(word: &str) -> bool {
    matches!(
        word,
        "signed"
            | "unsigned"
            | "short"
            | "long"
            | "int"
            | "__int128"
            | "char"
            | "double"
            | "float"
            | "bool"
            | "void"
    )
}

fn has_explicit(tokens: &[Token], first: usize, end: usize, opaque: &BTreeSet<usize>) -> bool {
    if opaque.range(first..end).next().is_none() {
        return explicit_expression(&tokens[first..end]);
    }
    let visible: Vec<_> = (first..end)
        .filter(|i| !opaque.contains(i))
        .map(|i| tokens[i].clone())
        .collect();
    explicit_expression(&visible)
}

impl Parser {
    /// Exact LF-normalized spelling up to the first character of the end token.
    pub(super) fn cpp_between(&self, start: &Token, end: &Token) -> String {
        let mut result = String::new();
        for line in start.line..=end.line {
            let Some(text) = self.lines.get(line - 1) else {
                break;
            };
            if line > start.line {
                result.push('\n');
            }
            let skip = if line == start.line {
                start.column - 1
            } else {
                0
            };
            let stop = if line == end.line {
                end.column - 1
            } else {
                usize::MAX
            };
            result.extend(text.chars().skip(skip).take(stop.saturating_sub(skip)));
        }
        result
    }

    pub(super) fn cpp_range(&self, start: &Token, last: &Token) -> String {
        let mut text = self.cpp_between(start, last);
        text.push_str(&last.text);
        text
    }

    pub(super) fn cpp_group(&mut self) -> Result<Token, KumaError> {
        let start = self.current().clone();
        let mut expected = Vec::new();
        loop {
            let t = self.take();
            if t.kind == "EOF" {
                return Err(
                    KumaError::new("C++ の括弧が閉じられていません", start).with_code("KUMA_CPP")
                );
            }
            match t.text.as_str() {
                "(" => expected.push(")"),
                "[" => expected.push("]"),
                "{" => expected.push("}"),
                ")" | "]" | "}" => {
                    if expected.pop() != Some(t.text.as_str()) {
                        return Err(
                            KumaError::new("C++ の括弧が対応していません", t).with_code("KUMA_CPP")
                        );
                    }
                    if expected.is_empty() {
                        return Ok(t);
                    }
                }
                _ => {}
            }
        }
    }

    pub(super) fn cpp_angles(&mut self) -> Result<(), KumaError> {
        let start = self.expect("<")?;
        let mut depth = 1;
        while depth > 0 {
            match self.text() {
                "" | ";" | "{" | "}" => {
                    return Err(KumaError::new("C++ 型引数が閉じられていません", start)
                        .with_code("KUMA_CPP"))
                }
                "(" | "[" => {
                    self.cpp_group()?;
                    continue;
                }
                "<" => depth += 1,
                ">" => depth -= 1,
                ">>" if depth == 1 => return self.close_type_arguments(),
                ">>" => depth -= 2,
                _ => {}
            }
            self.take();
        }
        Ok(())
    }

    pub(super) fn cpp_type_name(&mut self) -> Result<String, KumaError> {
        self.soft_newlines();
        if self.accept("(") {
            return self.nested(|p| {
                p.group_depth += 1;
                let mut members = vec![p.cpp_type_name()?];
                while p.accept(",") {
                    p.newlines();
                    members.push(p.cpp_type_name()?);
                }
                p.soft_newlines();
                p.require(")", "タプル型を閉じる ) が必要です")?;
                p.group_depth -= 1;
                if members.len() < 2 {
                    return Err(p.err("括弧付きタプル型には2つ以上の型が必要です"));
                }
                Ok(format!("tuple<{}>", members.join(",")))
            });
        }
        let start = self.current().clone();
        while matches!(self.text(), "const" | "volatile") {
            self.take();
        }
        if cpp_builtin(self.text()) {
            while cpp_builtin(self.text()) {
                self.take();
            }
        } else {
            loop {
                self.identifier()?;
                if self.text() == "<" {
                    self.cpp_angles()?;
                }
                if !self.accept("::") {
                    break;
                }
            }
        }
        while matches!(self.text(), "*" | "**" | "&" | "&&" | "const" | "volatile") {
            self.take();
        }
        Ok(self
            .cpp_between(&start, self.current())
            .trim_end_matches(crate::mask::is_space)
            .to_owned())
    }

    /// Recognize the native prefix before applying the ordinary Kuma primary rules.
    pub(super) fn cpp_primary(&mut self) -> Result<Option<Node>, KumaError> {
        let start = self.current().clone();
        let pos = self.position;
        let upper = start.text.bytes().any(|b| b.is_ascii_uppercase())
            && !start.text.bytes().any(|b| b.is_ascii_lowercase());
        if start.kind == "IDENT"
            && (upper
                || self
                    .native_names()
                    .is_some_and(|n| n.preprocessing.macro_names.contains(&start.text)))
            && self.next(1) == "("
        {
            self.take();
            let end = self.cpp_group()?;
            let raw = self.cpp_range(&start, &end);
            return Ok(Some(Node::new("cpp_expr", start).with_value(raw)));
        }
        if start.kind == "CPP_LITERAL" {
            return Ok(Some(Node::spelled("cpp_expr", self.take())));
        }
        if start.text == "{" {
            if self.stock_dict_sites.contains(&(start.line, start.column)) {
                return Ok(None);
            }
            let end = self.cpp_group()?;
            let raw = self.cpp_range(&start, &end);
            return Ok(Some(Node::new("cpp_expr", start).with_value(raw)));
        }
        let global = start.text == "::" && self.peek(1).kind == "IDENT";
        if global
            || (start.kind == "IDENT" && !matches!(start.text.as_str(), "input" | "true" | "false"))
        {
            self.take();
            if global {
                self.identifier()?;
            }
            let mut qualified = global;
            while self.accept("::") {
                self.identifier()?;
                qualified = true;
            }
            if self.text() == "<" {
                let mark = self.mark();
                if self.cpp_angles().is_err() || !matches!(self.text(), "(" | "{" | "::") {
                    self.restore(mark);
                }
            }
            let typed = qualified || self.position > pos + 1;
            // Restrict unqualified braces to initializer and argument positions.
            // Elsewhere they may start a statement block.
            let braced = self.text() == "{"
                && (typed
                    || self.brace_argument_position == Some(pos)
                    || self.tokens[..pos]
                        .iter()
                        .rev()
                        .find(|t| t.kind != "NEWLINE" && t.text != "(")
                        .is_some_and(|t| t.text == ":="));
            if braced {
                self.cpp_group()?;
            }
            if typed || braced {
                let raw = self.cpp_range(&start, &self.tokens[self.position - 1]);
                return Ok(Some(
                    Node::new(if typed { "name" } else { "cpp_expr" }, start).with_value(raw),
                ));
            }
            self.position = pos;
        }
        if let Some(layout) = self.native_layout.as_deref() {
            if let Some(&opening) = layout.lambdas.get(&pos) {
                let close = layout.pairs[&opening];
                let capture_end = layout.pairs[&pos];
                let empty = self.tokens[pos + 1..capture_end]
                    .iter()
                    .all(|t| t.kind == "NEWLINE");
                let node = self
                    .native_sections(pos, close + 1, false)?
                    .unwrap_or_else(|| {
                        let raw = self.cpp_range(&start, &self.tokens[close]);
                        Node::new("cpp_expr", start).with_value(raw)
                    });
                self.position = close + 1;
                return Ok(Some(node.with("captureless_lambda", empty)));
            }
        }
        Ok(None)
    }

    pub(super) fn push_raw_section(sections: &mut Vec<Value>, start: &Token, text: String) {
        if !text.is_empty() {
            let anchor = Token::new("CPP_LITERAL", "", start.line, start.column, 0);
            sections.push(Value::Tuple(vec!["raw".into(), text.into(), anchor.into()]));
        }
    }

    /// Attach the parsed expression only for a single native return ending in
    /// a real semicolon. A synthesized terminator cannot prove this property.
    pub fn attach_lambda_return_expression(&mut self, node: &mut Node) {
        if node.kind != "lambda" || node.extra.get("expression") == Some(&Value::Bool(true)) {
            return;
        }
        let Some([body]) = node.extra.get("body").and_then(Value::as_list) else {
            return;
        };
        let Some(stmt) = body.as_node() else { return };
        if stmt.kind != "cpp_stmt"
            || !stmt.value.as_str().is_some_and(|s| {
                s.trim_start_matches(crate::mask::is_space)
                    .starts_with("return")
            })
        {
            return;
        }
        let Some(index) = self
            .tokens
            .iter()
            .position(|t| t.line == stmt.token.line && t.column == stmt.token.column)
        else {
            return;
        };
        if self.at(index).text != "return" {
            return;
        }
        let saved = self.mark();
        self.position = index + 1;
        self.soft_newlines();
        if self.text() != ";" {
            if let Ok(value) = self.expression(0) {
                self.soft_newlines();
                if self.text() == ";" {
                    node.extra.insert("return_expression".into(), value.into());
                }
            }
        }
        self.restore(saved);
    }

    /// Parse a direct member identified by NativeLayout, preserving unmodified
    /// native spellings when just the final semicolon must be inserted.
    pub fn field_initializer(
        &mut self,
        start: usize,
        member: MemberRange,
        opaque: &BTreeSet<usize>,
    ) -> Result<Option<Node>, KumaError> {
        let end = member.end;
        if start >= end || end >= self.tokens.len() {
            return Ok(None);
        }
        let Some(last) = (start..end)
            .rev()
            .find(|&i| self.tokens[i].kind != "NEWLINE")
        else {
            return Ok(None);
        };
        let saved = self.mark();
        let boundary = self.tokens[end].clone();
        if !member.terminated {
            self.tokens[end] =
                Token::new(";", ";", boundary.line, boundary.column, boundary.indent);
        }
        let result = self.read_field(start, last, member, opaque);
        self.restore(saved);
        self.tokens[end] = boundary;
        result
    }

    fn raw_field(
        &mut self,
        start: usize,
        last: usize,
        first: Option<usize>,
    ) -> Result<Option<Node>, KumaError> {
        let token = self.at(start);
        let raw = self.cpp_range(token, self.at(last));
        let mut field = Node::new("cpp_field_raw", token.clone()).with_value(raw);
        if let Some(first) = first {
            let prefix = self.cpp_between(token, self.at(first));
            let initializer = self.native_sections(first, last + 1, false)?;
            field = field
                .with("prefix", prefix)
                .with("initializer", initializer);
        }
        Ok(Some(field))
    }

    fn read_field(
        &mut self,
        start: usize,
        last: usize,
        member: MemberRange,
        opaque: &BTreeSet<usize>,
    ) -> Result<Option<Node>, KumaError> {
        self.position = start;
        let mut is_static = false;
        let mut inline_or_constexpr = false;
        while matches!(
            self.text(),
            "inline" | "static" | "constexpr" | "constinit" | "mutable"
        ) {
            is_static |= self.text() == "static";
            inline_or_constexpr |= matches!(self.text(), "inline" | "constexpr");
            self.take();
        }
        let annotation = if self.next(1) != ":=" {
            let Ok(ty) = self.cpp_type_name() else {
                return Ok(None);
            };
            if self.current().kind != "IDENT" {
                return Ok(None);
            }
            Some(ty)
        } else {
            None
        };
        let name = self.take();
        if !matches!(self.text(), "=" | ":=") {
            if !member.terminated && self.position == member.end {
                return self.raw_field(start, last, None);
            }
            if !member.terminated && self.text() == "{" {
                return self.raw_field(start, last, Some(self.position));
            }
            return Ok(None);
        }
        let operator = self.take();
        let first = self.position;
        if first > member.end {
            return Ok(None);
        }
        if operator.text != ":=" && !has_explicit(&self.tokens, first, member.end, opaque) {
            if member.terminated {
                return Ok(None);
            }
            return self.raw_field(start, last, Some(first));
        }
        self.group_depth = 1;
        self.soft_newlines();
        let mut value = self.rhs(false)?;
        if annotation.is_none() {
            self.attach_lambda_return_expression(&mut value);
        }
        self.soft_newlines();
        if self.position != member.end {
            return Err(self
                .err("Kumaのフィールド初期化は一つずつ宣言してください")
                .with_code("KUMA_CPP"));
        }
        let closure = annotation.is_none() && captureless_field_closure(&value);
        if annotation.is_none() && !inferred_field_safe(&value) && !closure {
            return Err(KumaError::new(
                "このフィールド初期化には型を明示してください（例: int value := 式;）",
                name,
            )
            .with_code("KUMA_CPP"));
        }
        if is_static && !inline_or_constexpr {
            return Err(KumaError::new(
                "staticフィールドの初期値にはinlineまたはconstexprも指定してください",
                name,
            )
            .with_code("KUMA_CPP"));
        }
        let token = self.at(start);
        let prefix = self.cpp_between(
            token,
            if annotation.is_some() {
                &operator
            } else {
                &name
            },
        );
        let closing = member.terminated.then(|| self.at(member.end).clone());
        Ok(Some(
            Node::new("cpp_field_initializer", token.clone())
                .with_value(name.text.clone())
                .with_children(vec![value])
                .with("type", annotation)
                .with("prefix", prefix)
                .with("name_token", name)
                .with("operator", operator)
                .with("closing", closing)
                .with("static", is_static)
                .with("closure", closure),
        ))
    }

    /// Edits for explicit Kuma expressions only. Returned endpoints are
    /// exclusive and omit trailing physical newlines and comments.
    pub fn constructor_expressions(
        &mut self,
        ranges: &[(usize, usize)],
        opaque: &BTreeSet<usize>,
    ) -> Result<BTreeMap<usize, (usize, Node)>, KumaError> {
        let mut edits = BTreeMap::new();
        for &(first, end) in ranges {
            if first >= end
                || end > self.tokens.len()
                || !has_explicit(&self.tokens, first, end, opaque)
            {
                continue;
            }
            let saved = self.mark();
            self.position = first;
            self.group_depth = 1;
            let result = self.rhs(false).and_then(|value| {
                self.soft_newlines();
                if self.position != end {
                    return Err(self
                        .err("このコンストラクタ初期化式はKuma式として解析できません")
                        .with_code("KUMA_CPP"));
                }
                Ok(value)
            });
            self.restore(saved);
            let value = result?;
            let mut stop = end;
            while stop > first && self.tokens[stop - 1].kind == "NEWLINE" {
                stop -= 1;
            }
            edits.insert(first, (stop, value));
        }
        Ok(edits)
    }
}
