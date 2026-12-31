use super::*;

impl Parser {
    pub(super) fn statement(
        &mut self,
        check_indent: bool,
        end_at: &[&str],
    ) -> Result<Node, KumaError> {
        if self.native_layout.is_some() && check_indent && end_at.is_empty() {
            return self.nested(Self::mixed_statement);
        }
        self.nested(|p| p.statement_inner(check_indent, end_at))
    }
    pub(super) fn statement_inner(
        &mut self,
        check_indent: bool,
        end_at: &[&str],
    ) -> Result<Node, KumaError> {
        let start = self.current().clone();
        if check_indent {
            self.structural_indent(&start)?
        }
        if start.kind == "KUMA_MAIN" {
            self.take();
            let body = self.block(&start)?;
            if body.is_empty() {
                return Err(KumaError::new("main の本体を空にできません", start));
            }
            return Ok(Node::new("main_entry", start).with("body", body));
        }
        if start.kind == "CPP23" {
            let (anchor, fragment) = self
                .fragments
                .get(&(start.line, start.column))
                .ok_or_else(|| self.err("C++の文と原文の位置が一致しません"))?
                .clone();
            self.take();
            let mut operands = Vec::new();
            while self.current().kind == "CPP23_OPERAND" {
                self.take();
                operands.push(self.expression(0)?);
            }
            let mut node = Node::new("cpp23", anchor.clone()).with_children(operands);
            if fragment.form().is_header() {
                let body = self.block(&anchor)?;
                let otherwise = if fragment.form() == crate::cpp23::Form::If {
                    self.else_body(&anchor)?
                } else {
                    Vec::new()
                };
                node = node.with("body", body).with("else", otherwise);
            } else {
                self.end_statement(end_at)?;
            }
            return Ok(node.with_value(Value::Cpp23(fragment)));
        }
        if self.pure_mode && self.text() == "cpp" && self.next(1) == "{" {
            self.take();
            let statement = self.cpp_region(start, false)?;
            self.end_statement(&[])?;
            return Ok(statement);
        }
        if self.record_depth > 0 {
            let ty = self.type_name()?;
            let mut names = Vec::new();
            loop {
                let name = self.identifier()?;
                if let Some(sites) = &mut self.sites {
                    sites
                        .fields
                        .entry((start.line, start.column))
                        .or_default()
                        .insert(name.text.clone(), name.clone());
                }
                names.push(name.text);
                if !self.accept(",") {
                    break;
                }
            }
            self.end_statement(&[])?;
            return Ok(Node::new("field", start).with_value(names).with("type", ty));
        }
        match start.text.as_str() {
            "struct" => {
                self.take();
                let name = self.identifier()?;
                self.record_depth += 1;
                let fields = self.block(&start);
                self.record_depth -= 1;
                Ok(Node::spelled("record", name).with("fields", fields?))
            }
            "fn" | "def" => {
                self.take();
                let name = self.identifier()?;
                let params = self.parameters(true, None)?;
                let result = if self.accept("->") {
                    Some(self.type_name()?)
                } else if start.text != "fn" || !self.pure_mode {
                    return Err(self.err("通常関数の戻り値型は -> i64 のように明示してください"));
                } else {
                    None
                };
                self.function_body(start, name, params, result)
            }
            "main" if !self.cpp && self.next(1) == ":" => self.main_entry(start),
            "if" => self.if_statement(),
            "try" if self.pure_v2 => self.try_statement(),
            "throw" if self.pure_v2 => self.throw_statement(),
            "catch" | "finally"
                if self.pure_v2
                    && (start.text == "catch"
                        || self.peek(1).kind == "NEWLINE"
                        || self.next(1) == "{") =>
            {
                Err(self.err(format!("{} に対応する try がありません", start.text)))
            }
            "switch" if !self.cpp && self.switch_ahead() => self.switch_statement(),
            "do" if self.pure_v2
                && self.pure_mode
                && (self.next(1) == "{"
                    || self.peek(1).kind == "NEWLINE" && {
                        let first = self.at(self.skip_lines(self.position + 1));
                        first.indent > start.indent || first.text == "{"
                    }) =>
            {
                self.take();
                let body = self.block(&start)?;
                self.newlines();
                self.expect("while")?;
                let (init, condition) = self.control_header("while")?;
                if init.is_some() {
                    return Err(self.err("do の末尾の while には条件式を書いてください"));
                }
                self.end_statement(end_at)?;
                Ok(Node::new("do_while", start)
                    .with_children(vec![condition])
                    .with("body", body)
                    .with("initializer", Value::Null))
            }
            "while" => {
                self.take();
                let (initializer, condition) = self.control_header("while")?;
                let body = self.block(&start)?;
                Ok(Node::new("while", start)
                    .with_children(vec![condition])
                    .with("body", body)
                    .with("initializer", initializer))
            }
            "rep" => self.rep_statement(),
            "for" => self.for_statement(),
            "break" | "continue" => {
                self.take();
                let jump = Node::new(&start.text, start.clone());
                if self.pure_v2 && !self.cpp && self.accept("if") {
                    let condition = self.expression(0)?;
                    self.end_statement(end_at)?;
                    return Ok(Node::new("if", start)
                        .with_children(vec![condition])
                        .with("body", vec![jump])
                        .with("else", Value::List(vec![]))
                        .with("initializer", Value::Null));
                }
                self.end_statement(&[])?;
                Ok(jump)
            }
            "read" | "write" => self.io_statement(),
            "return" => {
                if self.finally_function == Some(self.lambda_depth) {
                    return Err(self.err("finally から return で抜けることはできません"));
                }
                self.take();
                let direct_input = self.text() == "input" && self.next(1) == "(";
                let children = if self.at_end() {
                    vec![]
                } else {
                    vec![self.rhs(false)?]
                };
                self.end_statement(&[])?;
                let kind = if self.cpp || self.lambda_depth > 0 {
                    "return"
                } else {
                    "entry_return"
                };
                Ok(Node::new(kind, start)
                    .with_children(children)
                    .with("direct_input", direct_input))
            }
            "else" => Err(self.err("対応する if がありません。else の字下げを確認してください")),
            "function" | "class" | "namespace" | "using" | "template" => {
                Err(self.err("通常関数・独自型・C++ 宣言は現時点では未対応です"))
            }
            _ => self.declaration_or_expression(start, check_indent, end_at),
        }
    }
    fn io_statement(&mut self) -> Result<Node, KumaError> {
        let start = self.take();
        let read = start.text == "read";
        let first = self.current().clone();
        let mut targets = vec![];
        loop {
            let old = self.write_literal;
            if !read && self.current().kind == "STRING" {
                self.write_literal = Some(self.position)
            }
            let operand = self.rhs(false);
            self.write_literal = old;
            targets.push(operand?);
            if !self.accept(",") {
                break;
            }
            self.newlines();
        }
        let mut node = Node::new(start.text.clone(), start);
        if read && self.accept(":") {
            let marker =
                self.require("index1", "read の : の後に指定できるのは index1 だけです")?;
            if targets.len() != 1
                || targets[0].kind != "name"
                || targets[0].token != first
                || targets[0].value.as_str() != Some(&first.text)
            {
                return Err(KumaError::new(
                    "read : index1 の対象は宣言済みの変数名1つです",
                    marker,
                ));
            }
            node = node.with("index1", true)
        }
        self.end_statement(&[])?;
        Ok(node.with_children(targets))
    }
    fn declaration_or_expression(
        &mut self,
        start: Token,
        check_indent: bool,
        end_at: &[&str],
    ) -> Result<Node, KumaError> {
        if let Some(pattern) = self.reference_pattern(&[":="])? {
            self.expect(":=")?;
            self.newlines();
            let value = self.rhs(false)?;
            self.end_statement(&[])?;
            return Ok(Node::new("ref_declare", start)
                .with_children(vec![value])
                .with("pattern", pattern));
        }
        if let Some(pattern) = self.structured_pattern()? {
            let value = self.binding_initializer("構造化束縛", "初期値")?;
            self.end_statement(&[])?;
            return Ok(Node::new("structured_declare", start)
                .with_children(vec![value])
                .with("pattern", pattern));
        }
        if start.kind == "IDENT" || !self.cpp && start.text == "*" {
            if let Some(node) = self.short_declaration(&start, end_at)? {
                return Ok(node);
            }
        }
        if let Some(node) = self.try_declaration(&start, check_indent)? {
            return Ok(node);
        }
        self.assignment_or_expression(start, end_at)
    }
    fn short_declaration(
        &mut self,
        start: &Token,
        end_at: &[&str],
    ) -> Result<Option<Node>, KumaError> {
        let mark = self.position;
        let mut rests = vec![];
        let mut names = vec![];
        loop {
            if !self.cpp && self.accept("*") {
                rests.push(names.len())
            }
            if !names.is_empty() && end_at.contains(&",") && self.current().kind != "IDENT" {
                self.position = mark;
                return Ok(None);
            }
            names.push(self.identifier()?);
            if !self.accept(",") {
                break;
            }
            self.newlines()
        }
        if !self.accept(":=") {
            self.position = mark;
            return Ok(None);
        }
        if rests.len() > 1 {
            return Err(KumaError::new(
                "残りの要素を受け取る * は宣言に1つだけ指定してください",
                start.clone(),
            ));
        }
        self.newlines();
        let mut value = self.rhs(false)?;
        self.end_statement(&[])?;
        if rests.is_empty()
            && names.len() > 1
            && value.kind == "call"
            && value.value.as_str() == Some("input")
            && value.children.is_empty()
            && !matches!(value.extra.get("kwargs"),Some(Value::Map(kwargs)) if !kwargs.is_empty())
        {
            if let Some(Value::List(types)) = value.extra.get_mut("types") {
                if types.len() > 1 && types.len() != names.len() {
                    return Err(KumaError::new(
                        "inputの型の数と分割宣言の名前の数を揃えてください",
                        value.token,
                    ));
                }
                if types.len() == 1
                    && types[0]
                        .as_str()
                        .is_some_and(|s| direct_scalar(s) || s == "std::string")
                {
                    types.resize(names.len(), types[0].clone());
                }
            }
        }
        let fields: Vec<_> = names.iter().map(|t| t.text.clone()).collect();
        let mut node = Node::new("declare", start.clone())
            .with_value(fields)
            .with_children(vec![value])
            .with("type", Value::Null);
        if let Some(&index) = rests.first() {
            node = node.with("rest_index", index)
        }
        if names.len() > 1 {
            node = node.with("name_tokens", names)
        }
        Ok(Some(node))
    }
    pub(super) fn assignment_or_expression(
        &mut self,
        start: Token,
        end_at: &[&str],
    ) -> Result<Node, KumaError> {
        let left = self.statement_expression(&start)?;
        if names::ASSIGNMENTS.contains(&self.text()) {
            let op = self.take();
            let accessor = !self.cpp
                && left.kind == "method"
                && matches!(left.value.as_str(), Some("at" | "front" | "back" | "top"));
            let deref = self.pure_mode && left.kind == "unary" && left.value.as_str() == Some("*");
            let matrix = self.pure_mode && matches!(left.kind.as_str(), "call" | "invoke");
            if !(accessor
                || deref
                || matrix
                || matches!(left.kind.as_str(), "name" | "index" | "member" | "slice"))
            {
                return Err(KumaError::new(
                    "代入先は変数または配列要素である必要があります",
                    left.token,
                ));
            }
            self.newlines();
            let right = self.rhs(false)?;
            self.end_statement(end_at)?;
            return Ok(Node::new("assign", start)
                .with_value(op.text.clone())
                .with_children(vec![left, right])
                .with("operator_token", op));
        }
        self.end_statement(end_at)?;
        Ok(Node::new("exprstmt", start).with_children(vec![left]))
    }
}
