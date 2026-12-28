//! Delimit declarations before interpreting their bodies as mixed code.
//! The caller is responsible for distinguishing statements from declarations.
use super::*;

impl Parser {
    pub(super) fn starts_raw_declaration(&self) -> bool {
        match self.text() {
            "template" | "namespace" | "class" | "using" | "typedef" | "enum" => true,
            "struct" => matches!(
                self.at(self.skip_lines(self.position + 2)).text.as_str(),
                "{" | ":" | "final"
            ),
            _ => false,
        }
    }

    // A function-try-block includes every complete catch handler. An incomplete
    // handler must remain visible to subsequent parsing and diagnostics.
    fn native_definition_end(&mut self, opening: usize) -> Option<usize> {
        let mut end = *self.native_layout()?.pairs.get(&opening)? + 1;
        loop {
            let catch = self.skip_lines(end);
            if self.at(catch).text != "catch" {
                break;
            }
            let params = self.skip_lines(catch + 1);
            if self.at(params).text != "(" {
                break;
            }
            let Some(&close) = self.native_layout()?.pairs.get(&params) else {
                break;
            };
            let handler = self.skip_lines(close + 1);
            if self.at(handler).text != "{" {
                break;
            }
            let layout = self.native_layout.as_deref_mut()?;
            let Some(&last) = layout.pairs.get(&handler) else {
                break;
            };
            layout.bodies.insert(handler);
            end = last + 1;
        }
        Some(end)
    }

    fn lowered_declaration(
        &mut self,
        first: usize,
        end: usize,
        main: bool,
    ) -> Result<Node, KumaError> {
        let lowered = self.lower_native_island(first, end, main)?;
        self.position = end;
        Ok(lowered.unwrap_or_else(|| {
            let start = self.at(first);
            Node::new("cpp_global", start.clone())
                .with_value(self.cpp_range(start, self.at(end - 1)))
        }))
    }

    pub(super) fn native_definition(&mut self) -> Result<Option<Node>, KumaError> {
        let first = self.position;
        let mut cursor = first;
        while cursor < self.tokens.len() {
            if cursor > first
                && self.at(cursor - 1).kind == "NEWLINE"
                && self.template_loop_body(cursor, true)
            {
                return Ok(None);
            }
            let Some(layout) = self.native_layout() else {
                return Ok(None);
            };
            if let Some(&open) = layout.functions.get(&cursor) {
                let mut previous = self.tokens[..cursor]
                    .iter()
                    .rev()
                    .filter(|t| t.kind != "NEWLINE");
                let name = previous.next();
                let main = name.is_some_and(|t| t.text == "main");
                let independent = name.is_some_and(|t| t.kind == "IDENT")
                    && !previous.next().is_some_and(|t| {
                        matches!(t.text.as_str(), "::" | "." | "->" | "~" | "operator")
                    })
                    && !self.tokens[first..open].iter().any(|t| t.text == "auto");
                let Some(end) = self.native_definition_end(open) else {
                    return Ok(None);
                };
                return self.lowered_declaration(first, end, main).map(|n| {
                    Some(
                        n.with("main", main)
                            .with("independent_function", independent),
                    )
                });
            }
            let token = self.at(cursor);
            if matches!(token.kind.as_str(), "EOF" | "CPP_DIRECTIVE")
                || matches!(token.text.as_str(), ";" | "{" | "}" | "=" | ":=" | "=>")
            {
                return Ok(None);
            }
            if matches!(token.text.as_str(), "(" | "[") {
                let Some(&close) = layout.pairs.get(&cursor) else {
                    return Ok(None);
                };
                cursor = close;
            }
            cursor += 1;
        }
        Ok(None)
    }

    pub(super) fn raw_declaration(&mut self) -> Result<Node, KumaError> {
        let first = self.position;
        if self.accept("template") {
            self.cpp_angles()?;
            self.newlines();
        }
        let terminated = matches!(
            self.text(),
            "struct" | "class" | "enum" | "using" | "typedef"
        );
        loop {
            if self.current().kind == "EOF" {
                return Err(
                    KumaError::new("C++宣言の終端がありません", self.at(first).clone())
                        .with_code("KUMA_CPP"),
                );
            }
            match self.text() {
                ";" => {
                    self.take();
                    break;
                }
                "{" => {
                    let opening = self.position;
                    self.cpp_group()?;
                    let header = self.native_layout().is_some_and(|layout| {
                        layout.requirements.contains(&opening)
                            || layout.initializers.contains(&opening)
                    });
                    if !terminated && !header {
                        self.position =
                            self.native_definition_end(opening).unwrap_or(self.position);
                        break;
                    }
                }
                "(" | "[" => {
                    self.cpp_group()?;
                }
                _ => {
                    self.take();
                }
            }
        }
        self.lowered_declaration(first, self.position, false)
    }

    pub(super) fn cpp_structured_binding_binds_input(&self, first: usize, end: usize) -> bool {
        if !self
            .native_names()
            .is_some_and(|n| n.preprocessing.simple_input_binding_safe)
        {
            return false;
        }
        let mut tokens = self.tokens[first..end]
            .iter()
            .filter(|t| t.kind != "NEWLINE")
            .peekable();
        let qualifier = |t: &&Token| matches!(t.text.as_str(), "const" | "volatile");
        while tokens.peek().is_some_and(qualifier) {
            tokens.next();
        }
        if tokens.next().is_none_or(|t| t.text != "auto") {
            return false;
        }
        if tokens.peek().is_some_and(qualifier) {
            tokens.next();
        }
        tokens.next_if(|t| matches!(t.text.as_str(), "&" | "&&"));
        if tokens.next().is_none_or(|t| t.text != "[") {
            return false;
        }
        let mut input = false;
        while let Some(name) = tokens.next() {
            if name.kind != "IDENT" {
                return false;
            }
            input |= name.text == "input";
            match tokens.next().map(|t| t.text.as_str()) {
                Some(",") => {}
                Some("]") => return input && tokens.next().is_none(),
                _ => return false,
            }
        }
        false
    }

    pub(super) fn cpp_parameters(
        &mut self,
        typed: bool,
        mut patterns: Option<&mut BTreeMap<usize, Value>>,
    ) -> Result<Vec<Value>, KumaError> {
        self.expect("(")?;
        self.group_depth += 1;
        self.newlines();
        let mut params = Vec::new();
        while self.text() != ")" {
            let pattern = if patterns.is_some() {
                self.arrow_binding_parameter()?
            } else {
                None
            };
            let value = if let (Some(pattern), Some(slots)) = (pattern, patterns.as_deref_mut()) {
                slots.insert(params.len(), pattern.into());
                Value::Tuple(vec!["".into(), Value::Null])
            } else {
                let mark = self.mark();
                let annotation = self.cpp_type_name()?;
                if self.current().kind == "IDENT" {
                    Value::Tuple(vec![self.take().text.into(), annotation.into()])
                } else {
                    self.restore(mark);
                    let name = self.identifier()?;
                    if typed {
                        return Err(KumaError::new("通常関数の引数には型が必要です", name)
                            .with_code("KUMA_CPP"));
                    }
                    Value::Tuple(vec![name.text.into(), Value::Null])
                }
            };
            params.push(value);
            self.newlines();
            if !self.accept(",") {
                break;
            }
            self.newlines();
        }
        self.expect(")")?;
        self.group_depth -= 1;
        Ok(params)
    }

    // The fallback for a function parsed through a simple typed declaration
    // examines the braces too. Its '**' and 'input' rules deliberately differ
    // from native_body_needs_lowering, which handles indexed native bodies.
    fn cpp_declaration_sugar(&mut self, open: usize, end: usize) -> bool {
        let tokens: Vec<_> = self.tokens[open..end].iter().collect();
        let mut square = 0isize;
        for (i, t) in tokens.iter().enumerate() {
            match t.text.as_str() {
                ":=" | "=>" | ".." | "**" | "**=" | "input" => return true,
                "map" | "filter" | "sum" | "sort" | "sorted" | "reverse" | "reversed"
                    if i > 0 && tokens[i - 1].text == "." =>
                {
                    return true
                }
                "[" => square += 1,
                "]" => square -= 1,
                "for" if square != 0 => return true,
                word if is_bare_call(word)
                    && tokens.get(i + 1).is_some_and(|next| next.text != "(") =>
                {
                    return true
                }
                _ => {}
            }
        }
        self.needs_native_shortcuts(&tokens)
            || self.ordering_call_needs_lowering(&tokens)
            || self.has_reference_loop(&(open..end).collect::<Vec<_>>())
    }

    fn cpp_function_declarator(
        &mut self,
        start: Token,
        name: Token,
        annotation: String,
    ) -> Result<Node, KumaError> {
        let mark = self.mark();
        self.cpp_group()?;
        while matches!(self.text(), "const" | "noexcept" | "override" | "final") {
            self.take();
        }
        if self.text() == "{" {
            let open = self.position;
            let close = self.cpp_group()?;
            let main = name.text == "main";
            if !self.cpp_declaration_sugar(open, self.position) {
                let source = self.cpp_range(&start, &close);
                return Ok(Node::new("cpp_global", start)
                    .with_value(source)
                    .with("main", main));
            }
            self.position = open;
            let header = self.cpp_range(&start, self.at(open - 1));
            let saved_main = self.native_in_main;
            self.native_in_main = main;
            self.lambda_depth += 1;
            let body = self.block(&start);
            self.lambda_depth -= 1;
            self.native_in_main = saved_main;
            let kind = if main {
                "cpp_main"
            } else {
                "cpp_function_body"
            };
            return Ok(Node::new(kind, start)
                .with_value(header)
                .with("main", main)
                .with("body", body?));
        }
        self.restore(mark);
        if let Ok(params) = self.cpp_parameters(true, None) {
            if self.current().kind == "NEWLINE"
                && self.at(self.skip_lines(self.position)).indent > start.indent
            {
                let signature_end = self.current().clone();
                match self.function_body(start.clone(), name, params, Some(annotation)) {
                    Ok(node) => return Ok(node.with("kuma_signature_end", signature_end)),
                    Err(e) if e.code == "KUMA_SYNTAX_LIMIT" => return Err(e),
                    Err(_) => {}
                }
            }
        }
        self.restore(mark);
        let last = self.cpp_group()?;
        self.end_statement(&[])?;
        let source = self.cpp_range(&start, &last);
        Ok(Node::new("cpp_stmt", start).with_value(source + ";"))
    }

    pub(super) fn cpp_declaration(&mut self) -> Result<Option<Node>, KumaError> {
        let mark = self.mark();
        let start = self.current().clone();
        let annotation = match self.cpp_type_name() {
            Ok(annotation) => annotation,
            Err(e) if e.code == "KUMA_SYNTAX_LIMIT" => return Err(e),
            Err(_) => {
                self.restore(mark);
                return Ok(None);
            }
        };
        if self.text() == "[" && annotation.split(crate::mask::is_space).any(|s| s == "auto") {
            let open = self.current().clone();
            let close = self.cpp_group()?;
            let bindings = self.cpp_range(&open, &close);
            let local = self.cpp_structured_binding_binds_input(mark.0, self.position);
            self.expect("=")?;
            let value = self.rhs(false)?;
            self.end_statement(&[])?;
            return Ok(Some(
                Node::new("cpp_binding", start)
                    .with_value(format!("{annotation} {bindings}"))
                    .with_children(vec![value])
                    .with("local_input_declaration", local),
            ));
        }
        if self.current().kind != "IDENT" {
            self.restore(mark);
            return Ok(None);
        }
        let name = self.take();
        if self.native_depth == 0
            && self.native_names().is_some_and(|n| n.has_native_main)
            && matches!(self.text(), "=" | "{" | "[" | "," | ";")
        {
            let after_name = self.position;
            self.position = mark.0;
            if let Some(mut native) = self.native_statement()? {
                native.kind = "cpp_global".to_owned();
                return Ok(Some(native));
            }
            self.position = after_name;
        }
        if self.text() == "(" {
            return self
                .cpp_function_declarator(start, name, annotation)
                .map(Some);
        }
        if self.accept("=") {
            self.newlines();
            let value = self.rhs(false)?;
            self.end_statement(&[])?;
            let matrix = start.text == "matrix"
                && value.kind == "call"
                && value.token.text == "matrix"
                && matches!(self.current().kind.as_str(), "NEWLINE" | "EOF")
                && self.at(self.skip_lines(self.position)).text != ";";
            let names = vec![name.text.clone()];
            let node = Node::new("declare", name)
                .with_value(names)
                .with_children(vec![value])
                .with("type", annotation);
            return Ok(Some(if matrix {
                node.with("kuma_matrix_type_token", start)
            } else {
                node
            }));
        }
        if self.at_end() || matches!(self.text(), "{" | "[" | ",") {
            let input = name.text == "input" && self.text() != ",";
            while !self.at_end() {
                if matches!(self.text(), "{" | "[" | "(") {
                    self.cpp_group()?;
                } else {
                    self.take();
                }
            }
            let source = self.cpp_range(&start, self.at(self.position - 1));
            return Ok(Some(
                Node::new("cpp_stmt", start)
                    .with_value(source + ";")
                    .with("local_input_declaration", input),
            ));
        }
        self.restore(mark);
        Ok(None)
    }
}
