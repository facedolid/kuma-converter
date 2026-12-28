use super::*;

fn power(op: &str) -> Option<u8> {
    Some(match op {
        ".." => 2,
        "||" => 3,
        "&&" => 4,
        "|" => 5,
        "^" => 6,
        "&" => 7,
        "==" | "!=" => 8,
        "<" | ">" | "<=" | ">=" => 9,
        "<<" | ">>" => 10,
        "+" | "-" => 11,
        "*" | "/" | "%" => 12,
        "**" => 14,
        _ => return None,
    })
}

impl Parser {
    fn grouped_print_argument(&self, start: &Token) -> bool {
        let t = self.current();
        if self.cpp || start.text != "print" || t.line != start.line || Self::joined(start, t) {
            return false;
        }
        let mut stack = vec![];
        for i in self.position..self.tokens.len() {
            let t = self.at(i);
            match t.text.as_str() {
                "(" => stack.push(")"),
                "[" => stack.push("]"),
                "{" => stack.push("}"),
                ")" | "]" | "}" => {
                    if stack.pop() != Some(t.text.as_str()) {
                        return false;
                    }
                    if stack.is_empty() {
                        let j = self.skip_lines(i + 1);
                        return matches!(self.at(i + 1).text.as_str(), "[" | "++" | "--")
                            || self.at(j).text == "." && self.at(j + 1).kind == "IDENT";
                    }
                }
                _ => {}
            }
        }
        false
    }
    fn next_initializer(&self, declarator: bool) -> bool {
        if !declarator || self.text() != "," {
            return false;
        }
        let pos = self.skip_lines(self.position + 1);
        self.at(pos).kind == "IDENT" && matches!(self.at(pos + 1).text.as_str(), "=" | "{")
    }
    pub(super) fn rhs(&mut self, declarator: bool) -> Result<Node, KumaError> {
        if self.native_layout.is_some() {
            self.reject_ambiguous_local_input()?;
        }
        let saved = self.chain_comparisons;
        if self.native_layout.is_some()
            && self.tokens[..self.position]
                .iter()
                .rev()
                .find(|t| t.kind != "NEWLINE")
                .is_some_and(|t| t.text == ":=")
        {
            self.chain_comparisons = true;
        }
        let result = self.parse_rhs(declarator);
        self.chain_comparisons = saved;
        result
    }
    fn parse_rhs(&mut self, declarator: bool) -> Result<Node, KumaError> {
        let start = self.current().clone();
        let following = self.next(1);
        if let Some(names) = self.native_names().filter(|_| start.kind == "IDENT") {
            let macro_call = following == "("
                && (names.preprocessing.macro_names.contains(&start.text)
                    || start.text.chars().any(|c| c.is_ascii_uppercase())
                        && !start.text.chars().any(|c| c.is_ascii_lowercase()));
            if macro_call || following == "<" && names.bare_functions.contains(&start.text) {
                return self.expression(0);
            }
            if matches!(following, "." | "->" | "::") {
                if let Some(node) = self.qualified_bare_call() {
                    return Ok(node);
                }
            }
        }
        let following = self.next(1);
        let user = self.bare_functions.contains(&start.text);
        if start.kind != "IDENT"
            || following == "=>"
            || (!user && !is_bare_call(self.text()))
            || (self.cpp
                && self.text() == "debug"
                && following == "::"
                && Self::joined(&start, self.peek(1)))
            || names::ASSIGNMENTS.contains(&following)
            || (self.text() != "input" && matches!(power(following), Some(8 | 9)))
            || (user
                && (matches!(self.peek(1).kind.as_str(), "NEWLINE" | "EOF")
                    || matches!(following, ";" | "}")))
        {
            return self.expression(0);
        }
        self.take();
        let types = if start.text == "input" && self.accept("<") {
            self.type_arguments_after_open()?
        } else {
            vec![]
        };
        if self.text() == "(" && !self.grouped_print_argument(&start) {
            if types.is_empty() {
                if let Some(spread) = self.named_call_spread(&start)? {
                    return self.expression_tail(spread, 0);
                }
            }
            let (args, kwargs) = self.arguments(Arguments::default())?;
            let call = Node::spelled("call", start)
                .with_children(args)
                .with("types", types)
                .with("kwargs", kwargs);
            return self.expression_tail(call, 0);
        }
        if start.text == "input" && power(self.text()).is_some() {
            return Err(self.err("input を計算に使う場合は input()、個数を指定する場合は input(...) と書いてください"));
        }
        let mut args = vec![];
        if !self.at_end() && !self.next_initializer(declarator) {
            loop {
                if self.current().kind == "IDENT" && self.next(1) == "=" {
                    return Err(self.err("オプション付きの呼び出しには () が必要です"));
                }
                args.push(self.expression(0)?);
                if self.next_initializer(declarator) || !self.accept(",") {
                    break;
                }
                self.newlines();
            }
        }
        Ok(Node::spelled("call", start)
            .with_children(args)
            .with("types", types)
            .with("kwargs", Value::Map(BTreeMap::new())))
    }
    pub fn expression(&mut self, minimum: u8) -> Result<Node, KumaError> {
        let saved = self.brace_argument_position;
        if self.brace_argument_depth == Some(self.group_depth) {
            self.mark_brace_argument(minimum);
        }
        let result = self.nested(|p| {
            p.soft_newlines();
            let left = match p.text() {
                "++" | "--" => p.prefix(if p.cpp { "unary" } else { "scalar_update" }, 15)?,
                "+" | "-" | "!" | "~" => p.prefix("unary", 13)?,
                "*" | "&" if p.native_layout.is_some() => p.prefix("unary", 13)?,
                "**" if p.native_layout.is_some() => {
                    let op = p.take();
                    let deref = |n| {
                        Node::new("unary", op.clone())
                            .with_value("*")
                            .with_children(vec![n])
                    };
                    deref(deref(p.expression(13)?))
                }
                "*" if p.pure_mode => p.prefix("unary", 15)?,
                _ => p.primary()?,
            };
            p.expression_tail(left, minimum)
        });
        self.brace_argument_position = saved;
        result
    }
    fn prefix(&mut self, kind: &str, minimum: u8) -> Result<Node, KumaError> {
        let t = self.take();
        self.newlines();
        Ok(Node::spelled(kind, t).with_children(vec![self.expression(minimum)?]))
    }
    fn expression_tail(&mut self, mut left: Node, minimum: u8) -> Result<Node, KumaError> {
        let mut chain = 0;
        loop {
            self.soft_newlines();
            if self.current().kind == "NEWLINE" {
                let i = self.skip_lines(self.position);
                if self.at(i).text == "." {
                    self.position = i
                }
            }
            // Bound left-deep trees too, since clients recursively walk and drop them.
            chain += 1;
            if chain > 512 {
                return Err(self
                    .err("式の連結が長すぎます")
                    .with_code("KUMA_SYNTAX_LIMIT"));
            }
            match self.text() {
                "++" | "--" => {
                    let kind = if self.cpp { "postfix" } else { "scalar_update" };
                    left = Node::spelled(kind, self.take())
                        .with_children(vec![left])
                        .with("postfix", true);
                }
                "(" | "[" => {
                    if self.at(self.position.saturating_sub(1)).kind == "NEWLINE" {
                        break;
                    }
                    left = if self.text() == "(" {
                        self.call(left)?
                    } else {
                        self.subscript(left)?
                    };
                }
                "." => left = self.member(left)?,
                "->" if self.cpp => left = self.member(left)?,
                "?" if minimum <= 1 => {
                    let op = self.take();
                    self.newlines();
                    let yes = self.expression(0)?;
                    self.expect(":")?;
                    self.newlines();
                    let no = self.expression(1)?;
                    left = Node::new("ternary", op).with_children(vec![left, yes, no]);
                }
                _ => {
                    if !self.cpp
                        && self.text() == "<"
                        && matches!(left.kind.as_str(), "name" | "member")
                        && left.value.as_str() == Some("range_sum")
                    {
                        if let Some(edges) = self.range_edges() {
                            let (args, kwargs) = self.arguments(Arguments::default())?;
                            left.children.extend(args);
                            let kind = if left.kind == "name" {
                                "call"
                            } else {
                                "method"
                            };
                            left = Node::new(kind, left.token)
                                .with_value(left.value)
                                .with_children(left.children)
                                .with("kwargs", kwargs)
                                .with("range_edges", edges);
                            continue;
                        }
                    }
                    let Some(prec) = power(self.text()).filter(|v| *v >= minimum) else {
                        break;
                    };
                    let token = self.take();
                    self.newlines();
                    let right =
                        self.expression(if token.text == "**" { prec } else { prec + 1 })?;
                    if prec == 9 && self.chain_comparisons {
                        self.soft_newlines();
                        if power(self.text()) == Some(9) {
                            let mut operands = vec![left, right];
                            let mut operators = vec![token.clone()];
                            while power(self.text()) == Some(9) {
                                operators.push(self.take());
                                self.newlines();
                                operands.push(self.expression(10)?);
                                self.soft_newlines();
                            }
                            left = Node::new("compare_chain", token)
                                .with_children(operands)
                                .with("operators", operators);
                            continue;
                        }
                    }
                    left = Node::spelled("binary", token).with_children(vec![left, right]);
                }
            }
        }
        Ok(left)
    }
    fn range_edges(&mut self) -> Option<Vec<bool>> {
        let mark = self.position;
        self.take();
        let mut edges = vec![];
        while matches!(self.text(), "true" | "false") {
            edges.push(self.take().text == "true");
            if self.accept(",") {
                continue;
            }
            if self.accept(">") && self.text() == "(" {
                return Some(edges);
            }
            break;
        }
        self.position = mark;
        None
    }
    fn call(&mut self, left: Node) -> Result<Node, KumaError> {
        let token = self.current().clone();
        if left.kind == "name" && left.value.as_str() == Some(&left.token.text) {
            if let Some(node) = self.named_call_spread(&left.token)? {
                return Ok(node);
            }
        }
        let trace_names = !self.cpp && left.kind == "name" && left.value.as_str() == Some("trace");
        let (mut args, kwargs) = self.arguments(Arguments {
            trace_names,
            ..Default::default()
        })?;
        if left.kind == "name" {
            Ok(Node::new("call", left.token)
                .with_value(left.value)
                .with_children(args)
                .with("types", Value::List(vec![]))
                .with("kwargs", kwargs))
        } else {
            args.insert(0, left);
            Ok(Node::new("invoke", token)
                .with_children(args)
                .with("kwargs", kwargs))
        }
    }
    fn slice_colon(&mut self) -> bool {
        if self.text() != "::" {
            return self.accept(":");
        }
        let t = self.current();
        let colon = Token::new(":", ":", t.line, t.column + 1, t.indent);
        let original = std::mem::replace(&mut self.tokens[self.position], colon);
        // Python's pure grammar only rolls back split template angles.
        // A failed brace initializer leaves the second colon as the token
        // seen when reparsing a comprehension. Native trials additionally
        // restore all original spellings for opaque C++ ranges.
        if self.cpp {
            self.type_splits.push((self.position, original));
        }
        true
    }
    fn subscript(&mut self, left: Node) -> Result<Node, KumaError> {
        let token = self.take();
        self.group_depth += 1;
        self.soft_newlines();
        let first = if matches!(self.text(), ":" | "::") {
            None
        } else {
            Some(self.expression(0)?)
        };
        self.soft_newlines();
        let mut children = vec![left];
        let node = if self.slice_colon() {
            self.soft_newlines();
            let stop = if matches!(self.text(), ":" | "::" | "]") {
                None
            } else {
                Some(self.expression(0)?)
            };
            self.soft_newlines();
            let step = if self.slice_colon() {
                self.soft_newlines();
                if self.text() == "]" {
                    None
                } else {
                    Some(self.expression(0)?)
                }
            } else {
                None
            };
            let parts = [first, stop, step];
            let present: Vec<bool> = parts.iter().map(Option::is_some).collect();
            children.extend(parts.into_iter().flatten());
            Node::new("slice", token)
                .with_children(children)
                .with("present", present)
        } else {
            children.extend(first);
            Node::new("index", token).with_children(children)
        };
        self.soft_newlines();
        self.expect("]")?;
        self.group_depth -= 1;
        Ok(node)
    }
    fn member(&mut self, left: Node) -> Result<Node, KumaError> {
        let pointer = self.take().text == "->";
        let name = self.identifier()?;
        let typed = !self.cpp
            && matches!(name.text.as_str(), "to_edge_list" | "write_graph")
            && self.text() == "<"
            && names::TYPES.contains(&self.next(1));
        let types = if typed {
            self.take();
            Some(self.type_arguments_after_open()?)
        } else {
            None
        };
        if !typed && self.text() != "(" {
            return Ok(Node::spelled("member", name)
                .with_children(vec![left])
                .with("pointer", pointer));
        }
        let opts = Arguments {
            adaptor_push: !self.cpp
                && matches!(name.text.as_str(), "push" | "push_back" | "push_front"),
            fill_index: (self.pure_mode && matches!(name.text.as_str(), "resize" | "assign"))
                .then_some(1),
            ..Default::default()
        };
        let (mut args, kwargs) = self.arguments(opts)?;
        args.insert(0, left);
        let node = Node::spelled("method", name)
            .with_children(args)
            .with("kwargs", kwargs);
        Ok(if let Some(types) = types {
            node.with("types", types)
        } else {
            node.with("pointer", pointer)
        })
    }
}
