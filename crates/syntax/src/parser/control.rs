//! Conditional statements, range loops and counted loops.

use super::*;

impl Parser {
    pub(super) fn control_condition(&mut self) -> Result<Node, KumaError> {
        if self.native_layout.is_some() {
            return self.native_control_condition();
        }
        self.control_condition_base()
    }
    pub(super) fn control_condition_base(&mut self) -> Result<Node, KumaError> {
        self.expression(0)
    }

    pub(super) fn parenthesized_semicolon_ahead(&self) -> bool {
        if self.text() != "(" || self.cpp {
            return false;
        }
        let mut depth = 0;
        for token in &self.tokens[self.position + 1..] {
            match token.kind.as_str() {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" if depth == 0 => break,
                ")" | "]" | "}" => depth -= 1,
                ";" if depth == 0 => return true,
                _ => {}
            }
        }
        false
    }

    pub(super) fn if_statement(&mut self) -> Result<Node, KumaError> {
        let start = self.expect("if")?;
        let (initializer, condition) = self.control_header("if")?;
        let body = self.block(&start)?;
        let otherwise = self.else_body(&start)?;
        Ok(Node::new("if", start)
            .with_children(vec![condition])
            .with("body", body)
            .with("else", otherwise)
            .with("initializer", initializer))
    }

    pub(super) fn else_body(&mut self, start: &Token) -> Result<Vec<Node>, KumaError> {
        let after_body = self.position;
        self.newlines();
        let otherwise = if self.text() == "else" && self.current().indent >= start.indent {
            let alternative = self.current().clone();
            if alternative.indent != start.indent {
                return Err(self
                    .err("else は対応する if と同じ段に置いてください")
                    .with_code("KUMA_LAYOUT"));
            }
            self.structural_indent(&alternative)?;
            self.take();
            if self.text() == "if" {
                vec![self.nested(Self::if_statement)?]
            } else if self.current().kind == "CPP23"
                && self
                    .fragments
                    .get(&(self.current().line, self.current().column))
                    .is_some_and(|(_, part)| part.form() == crate::cpp23::Form::If)
            {
                vec![self.statement(false, &[])?]
            } else {
                self.block(&alternative)?
            }
        } else {
            self.position = after_body;
            Vec::new()
        };
        Ok(otherwise)
    }

    pub(super) fn control_header(
        &mut self,
        keyword: &str,
    ) -> Result<(Option<Node>, Node), KumaError> {
        let initialized = keyword != "while"
            && (keyword == "if" || self.pure_mode)
            && self.parenthesized_semicolon_ahead();
        if keyword != "switch" && !initialized && (!self.pure_mode || self.text() != "(") {
            return Ok((None, self.control_condition()?));
        }
        let mark = self.mark();
        self.expect("(")?;
        self.group_depth += 1;
        let result = self.parenthesized_header(keyword, initialized, mark);
        self.group_depth = mark.1;
        result
    }

    fn parenthesized_header(
        &mut self,
        keyword: &str,
        initialized: bool,
        mark: Mark,
    ) -> Result<(Option<Node>, Node), KumaError> {
        let mut initializer = if initialized {
            self.control_initializer(keyword)?
        } else {
            None
        };
        let declared = if self.pure_mode {
            self.condition_declaration(matches!(keyword, "if" | "switch"))?
        } else {
            None
        };
        let condition = if let Some((init, value)) = declared {
            initializer = Some(match initializer {
                None => init,
                Some(first) => Node::new("control_initializers", first.token.clone())
                    .with_children(vec![first, init]),
            });
            value
        } else if initialized || keyword == "switch" {
            self.control_condition()?
        } else {
            // Preserve grouped expressions and any shift tokens that looked
            // like template delimiters while probing the declaration.
            self.restore(mark);
            return Ok((None, self.control_condition()?));
        };
        self.soft_newlines();
        self.expect(")")?;
        Ok((initializer, condition))
    }

    pub(super) fn condition_declaration(
        &mut self,
        allow_short: bool,
    ) -> Result<Option<(Node, Node)>, KumaError> {
        self.soft_newlines();
        let start = self.current().clone();
        let mark = self.mark();
        if allow_short && start.kind == "IDENT" {
            let name = self.identifier()?;
            self.soft_newlines();
            if self.accept(":=") {
                self.soft_newlines();
                let value = self.rhs(false)?;
                let init = Node::new("declare", start)
                    .with_value(vec![name.text.clone()])
                    .with_children(vec![value])
                    .with("type", Value::Null)
                    .with("readonly", false);
                return Ok(Some((init, Node::spelled("name", name))));
            }
            self.restore(mark);
        }
        let readonly = self.accept("const");
        let standard = self.standard_type_head(0);
        let trial = self.type_name().and_then(|ty| {
            self.soft_newlines();
            let name = self.identifier()?;
            self.soft_newlines();
            Ok((ty, name))
        });
        let (ty, name) = match trial {
            Ok(pair) if matches!(self.text(), "=" | "{") => pair,
            _ => {
                self.restore(mark);
                return Ok(None);
            }
        };
        let value = self.typed_initial_value(&ty, standard)?;
        let init = Node::new("declare", start)
            .with_value(vec![name.text.clone()])
            .with_children(vec![value])
            .with("type", (ty != "auto").then_some(ty))
            .with("readonly", readonly);
        Ok(Some((init, Node::spelled("name", name))))
    }

    pub(super) fn control_initializer(&mut self, keyword: &str) -> Result<Option<Node>, KumaError> {
        self.soft_newlines();
        let initializer = if self.pure_mode {
            let mut items = self.pure_control_initializers(keyword)?;
            if items.len() > 1 {
                Some(Node::new("control_initializers", items[0].token.clone()).with_children(items))
            } else {
                items.pop()
            }
        } else {
            let item = self.statement(false, &[])?;
            if !is_declaration(&item) {
                return Err(KumaError::new(
                    format!("{keyword} の ; の前には初期値を持つ宣言を書いてください"),
                    item.token,
                ));
            }
            Some(item)
        };
        self.soft_newlines();
        self.expect(";")?;
        self.soft_newlines();
        Ok(initializer)
    }

    pub(super) fn switch_ahead(&self) -> bool {
        self.next(1) == "("
            && self
                .closing_paren(self.position + 1)
                .is_some_and(|end| self.at(self.skip_lines(end + 1)).text == "{")
    }

    pub(super) fn switch_statement(&mut self) -> Result<Node, KumaError> {
        let start = self.expect("switch")?;
        let (initializer, subject) = self.control_header("switch")?;
        self.newlines();
        self.require("{", "switch の本体は { ... } で囲んでください")?;
        let mut cases = Vec::new();
        self.separators();
        while self.text() != "}" {
            if self.current().kind == "EOF" {
                return Err(self.err("switch を閉じる } がありません"));
            }
            if !matches!(self.text(), "case" | "default") {
                return Err(self.err("switch の本体には case または default が必要です"));
            }
            let label = self.take();
            self.structural_indent(&label)?;
            let values = if label.text == "case" {
                vec![self.expression(0)?]
            } else {
                Vec::new()
            };
            self.expect(":")?;
            self.separators();
            let mut body = Vec::new();
            while self.current().kind != "EOF" && !matches!(self.text(), "case" | "default" | "}") {
                let item = if self.text() == "{" {
                    Node::new("case_block", self.current().clone())
                        .with("body", self.block(&label)?)
                } else {
                    self.statement(true, &[])?
                };
                body.push(item);
                self.separators();
            }
            cases.push(
                Node::new("switch_label", label)
                    .with_children(values)
                    .with("body", body),
            );
        }
        let closing = self.take();
        self.structural_indent(&closing)?;
        Ok(Node::new("switch", start)
            .with_children(vec![subject])
            .with("cases", cases)
            .with("initializer", initializer))
    }

    pub(super) fn rep_count_hint(mut error: KumaError, token: &Token) -> KumaError {
        let note = "rep のカンマの後には回数の式が必要です。次の行を回数として読んでいるため、回数の書き忘れも確認してください。";
        let hint = match error.hint.take().filter(|s| !s.is_empty()) {
            Some(hint) => format!("{hint}\n{note}"),
            None => note.to_owned(),
        };
        if error.code == "KUMA_LAYOUT" {
            error = KumaError::new(
                "本体には { ... } または改行と字下げが必要です",
                token.clone(),
            );
        }
        error.hint = Some(hint);
        error
    }

    pub(super) fn rep_statement(&mut self) -> Result<Node, KumaError> {
        let start = self.expect("rep")?;
        let parenthesized = self.accept("(");
        if parenthesized {
            self.group_depth += 1;
            self.soft_newlines();
        }
        let name = self.identifier()?;
        self.soft_newlines();
        self.require(",", "rep は rep(i, n) または rep i, n と書いてください")?;
        self.newlines();
        let count = self.expression(0)?;
        if parenthesized {
            self.soft_newlines();
            self.expect(")")?;
            self.group_depth -= 1;
        }
        let first = self.at(self.skip_lines(self.position));
        let missing_body = first.text != "{"
            && (self.current().kind != "NEWLINE"
                || first.kind == "EOF"
                || first.text == "}"
                || first.indent <= start.indent);
        let body = self.block(&start).map_err(|error| {
            if count.token.line > start.line && missing_body {
                Self::rep_count_hint(error, &count.token)
            } else {
                error
            }
        })?;
        Ok(Node::new("rep", start)
            .with_value(name.text)
            .with_children(vec![count])
            .with("body", body))
    }

    pub(super) fn for_statement(&mut self) -> Result<Node, KumaError> {
        let start = self.expect("for")?;
        if (self.pure_mode || self.checked_marker_counted_iterator)
            && self.parenthesized_semicolon_ahead()
        {
            if self.pure_mode {
                return self.counted_for_statement(start);
            }
            let at = self.skip_lines(self.position + 1);
            if self.at(at).kind == "IDENT" && self.at(at + 1).text == ":=" {
                let mut node = self.counted_for_statement(start)?;
                Self::mark_checked_counted_iterator(&mut node)?;
                return Ok(node);
            }
        }
        let (pattern, ty, iterable) = if self.accept("(") {
            self.parenthesized_range()?
        } else {
            let pattern = match self.reference_pattern(&["in"])? {
                Some(pattern) => pattern,
                None => self.binding_pattern(true)?,
            };
            self.require("in", "範囲forは for x in iterable と書いてください")?;
            (pattern, None, self.for_iterable()?)
        };
        let body = self.block(&start)?;
        Ok(Node::new("for", start)
            .with_value(pattern.value.clone())
            .with_children(vec![iterable])
            .with("body", body)
            .with("type", ty)
            .with("pattern", pattern))
    }

    fn parenthesized_range(&mut self) -> Result<(Node, Option<String>, Node), KumaError> {
        self.group_depth += 1;
        self.soft_newlines();
        let mut pattern = self.structured_pattern()?;
        let mut declared_type = None;
        let marker_reference = if self.checked_marker_range_reference && pattern.is_none() {
            let offset = usize::from(self.text() == "const");
            matches!(self.next(offset), "i32" | "i64") && self.next(offset + 1) == "&"
        } else {
            false
        };
        let can_reference = self.pure_mode || marker_reference;
        let readonly = can_reference && pattern.is_none() && self.accept("const");
        let mut cpp_reference = false;
        if pattern.is_none()
            && (readonly
                || self.known_type(self.text())
                || self.standard_type_head(0)
                || self.point_type_head()
                || (!self.cpp && self.text() == "random_engine"))
        {
            let ty = self.type_name()?;
            declared_type = (ty != "auto").then_some(ty);
            cpp_reference = can_reference && self.accept("&");
            if readonly || cpp_reference {
                let mut binding = Node::spelled("bind_name", self.identifier()?)
                    .with("reference", cpp_reference)
                    .with("readonly", readonly)
                    .with("cpp_reference", cpp_reference);
                if marker_reference {
                    binding = binding.with("checked_marker_range_reference", true);
                }
                pattern = Some(binding);
            }
        }
        let pattern = match pattern {
            Some(p) => p,
            None => match self.reference_pattern(&[":", ")"])? {
                Some(reference) if declared_type.is_some() => {
                    return Err(KumaError::new(
                        "ref の範囲forでは要素型の注釈を省いてください",
                        reference.token,
                    )
                    .with_code("KUMA_BORROW"));
                }
                Some(reference) => reference,
                None => self.binding_pattern(true)?,
            },
        };
        self.soft_newlines();
        let iterable = if self.accept(":") {
            self.newlines();
            let value = self.expression(0)?;
            self.soft_newlines();
            self.expect(")")?;
            self.group_depth -= 1;
            value
        } else {
            if declared_type.is_some() || readonly || cpp_reference {
                return Err(self.err("型付き範囲forは for (型 x : iterable) と書いてください"));
            }
            self.require(
                ")",
                "C形式のforは未対応です。範囲forまたはrepを使ってください",
            )?;
            self.group_depth -= 1;
            self.expect("in")?;
            self.for_iterable()?
        };
        Ok((pattern, declared_type, iterable))
    }

    pub(super) fn counted_for_statement(&mut self, start: Token) -> Result<Node, KumaError> {
        self.expect("(")?;
        self.group_depth += 1;
        let header = self.counted_for_header(start.clone());
        self.group_depth -= 1;
        Ok(header?.with("body", self.block(&start)?))
    }

    fn counted_for_header(&mut self, start: Token) -> Result<Node, KumaError> {
        self.soft_newlines();
        let initializers = self.pure_control_initializers("for")?;
        self.soft_newlines();
        self.expect(";")?;
        self.soft_newlines();
        let (declaration, condition) = if self.text() == ";" {
            (None, Vec::new())
        } else if let Some((declaration, value)) = self.condition_declaration(true)? {
            (Some(declaration), vec![value])
        } else {
            (None, vec![self.control_condition()?])
        };
        self.soft_newlines();
        self.expect(";")?;
        self.soft_newlines();
        let updates = if self.text() == ")" {
            Vec::new()
        } else {
            self.control_operations(")")?
        };
        self.soft_newlines();
        self.expect(")")?;
        Ok(Node::new("counted_for", start)
            .with_children(condition)
            .with("initializers", initializers)
            .with("condition_declaration", declaration)
            .with("updates", updates))
    }

    pub(super) fn mark_checked_counted_iterator(node: &mut Node) -> Result<(), KumaError> {
        let Some(names) = checked_iterator_names(node) else {
            return Err(KumaError::new("ヘッダなし混在のC形式forは it := a.begin(); it != a.end(); ++it, ++counter に限ります", node.token.clone()));
        };
        node.extra
            .insert("checked_marker_counted_iterator".into(), names);
        Ok(())
    }

    pub(super) fn pure_control_initializers(
        &mut self,
        keyword: &str,
    ) -> Result<Vec<Node>, KumaError> {
        if self.text() == ";" {
            return Ok(Vec::new());
        }
        let item = self.statement(false, &[","])?;
        let operation = matches!(item.kind.as_str(), "assign" | "exprstmt");
        if !operation && !is_declaration(&item) {
            return Err(KumaError::new(
                format!("{keyword} の初期化には宣言・代入・式を指定してください"),
                item.token,
            ));
        }
        self.soft_newlines();
        let mut items = vec![item];
        if operation && self.accept(",") {
            self.soft_newlines();
            items.extend(self.control_operations(";")?);
        }
        Ok(items)
    }

    pub(super) fn control_operations(&mut self, end: &str) -> Result<Vec<Node>, KumaError> {
        let mut operations = Vec::new();
        loop {
            operations.push(self.assignment_or_expression(self.current().clone(), &[",", end])?);
            self.soft_newlines();
            if !self.accept(",") {
                return Ok(operations);
            }
            self.soft_newlines();
        }
    }

    pub(super) fn for_iterable(&mut self) -> Result<Node, KumaError> {
        self.expression(0)
    }
}

fn is_declaration(node: &Node) -> bool {
    matches!(
        node.kind.as_str(),
        "declare" | "declare_group" | "ref_declare" | "structured_declare"
    )
}

// The checked mixed marker permits this exact iterator idiom only. Check all
// names and operands before recording the tuple for the type checker.
fn checked_iterator_names(node: &Node) -> Option<Value> {
    let [initial] = node.extra.get("initializers")?.as_list()? else {
        return None;
    };
    let initial = initial.as_node()?;
    let [it] = initial.value.as_list()? else {
        return None;
    };
    let it = it.as_str()?;
    if initial.kind != "declare"
        || !matches!(initial.extra.get("type"), None | Some(Value::Null))
        || node.extra.get("condition_declaration")? != &Value::Null
    {
        return None;
    }
    let [condition] = node.children.as_slice() else {
        return None;
    };
    let [left, right] = condition.children.as_slice() else {
        return None;
    };
    let [step, count] = node.extra.get("updates")?.as_list()? else {
        return None;
    };
    let owner = method_owner(initial.children.first()?, "begin")?;
    let first = increment_name(step.as_node()?)?;
    let counter = increment_name(count.as_node()?)?;
    if first != it
        || owner == it
        || owner == counter
        || it == counter
        || condition.kind != "binary"
        || condition.value.as_str()? != "!="
        || left.kind != "name"
        || left.value.as_str()? != it
        || method_owner(right, "end")? != owner
    {
        return None;
    }
    Some(Value::Tuple(vec![owner.into(), it.into(), counter.into()]))
}

fn method_owner<'a>(method: &'a Node, name: &str) -> Option<&'a str> {
    let [receiver] = method.children.as_slice() else {
        return None;
    };
    if method.kind != "method"
        || method.value.as_str()? != name
        || receiver.kind != "name"
        || method.extra.get("pointer") == Some(&Value::Bool(true))
        || matches!(method.extra.get("kwargs"), Some(Value::Map(map)) if !map.is_empty())
        || matches!(method.extra.get("types"), Some(Value::List(types)) if !types.is_empty())
    {
        return None;
    }
    receiver.value.as_str()
}

fn increment_name(step: &Node) -> Option<&str> {
    let update = step.children.first()?;
    let operand = update.children.first()?;
    if step.kind != "exprstmt"
        || update.kind != "scalar_update"
        || update.value.as_str()? != "++"
        || update.token.text != "++"
        || operand.kind != "name"
    {
        return None;
    }
    operand.value.as_str()
}
