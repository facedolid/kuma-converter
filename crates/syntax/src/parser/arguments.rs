use super::*;
impl Parser {
    pub(super) fn arguments(&mut self, opts: Arguments<'_>) -> Result<Args, KumaError> {
        let saved = self.brace_argument_depth;
        // CppParser grants a braced C++ expression only at the depth of an
        // ordinary call. A spread call parses its own arguments without that
        // exemption, even when it is nested inside an ordinary call.
        if self.native_layout.is_some() && opts.spread_callee.is_none() {
            self.brace_argument_depth = Some(self.group_depth + 1);
        }
        let result = self.read_arguments(opts);
        self.brace_argument_depth = saved;
        result
    }
    fn read_arguments(&mut self, opts: Arguments<'_>) -> Result<Args, KumaError> {
        let opening = opts.opening.unwrap_or("(");
        let closing = if opening == "(" { ")" } else { "}" };
        self.expect(opening)?;
        self.group_depth += 1;
        self.soft_newlines();
        let mut args = vec![];
        let mut kwargs = BTreeMap::new();
        while self.text() != closing {
            let first = self.current().clone();
            if first.text == "..." && opts.spread_callee.is_none() {
                return Err(self
                    .err("引数の展開は名前付き関数への呼び出しに限ります")
                    .with_code("KUMA_CALL_SPREAD"));
            }
            if first.kind == "IDENT" && self.next(1) == "=" {
                if opts
                    .spread_callee
                    .is_some_and(|name| self.cpp || name != "print")
                {
                    return Err(self
                        .err("引数の展開とオプション引数は併用できません")
                        .with_code("KUMA_CALL_SPREAD"));
                }
                self.position += 2;
                self.newlines();
                if kwargs.contains_key(&first.text) {
                    return Err(KumaError::new(
                        format!("オプション {} が重複しています", first.text),
                        first,
                    ));
                }
                let operand = self.expression(0)?;
                if let Some(sites) = &mut self.sites {
                    sites
                        .keywords
                        .insert((operand.token.line, operand.token.column), first.clone());
                }
                kwargs.insert(first.text, operand);
            } else if !kwargs.is_empty() {
                return Err(self.err("位置引数はオプション引数より前に置いてください"));
            } else if let Some((first, width)) = opts
                .spread_callee
                .and_then(|_| self.call_ellipsis(self.position))
            {
                self.position += width;
                self.soft_newlines();
                if self.current().kind == "EOF" || matches!(self.text(), ")" | ",") {
                    return Err(
                        KumaError::new("... の後に展開元の式を書いてください", first)
                            .with_code("KUMA_CALL_SPREAD"),
                    );
                }
                args.push(
                    Node::new("spread_element", first).with_children(vec![self.expression(0)?]),
                );
            } else {
                let kind = if opts.fill_index == Some(args.len()) {
                    Some("direct_init")
                } else {
                    opts.brace_elements
                        .or((opts.adaptor_push && args.is_empty()).then_some("adaptor_init"))
                };
                let mut arg = match kind.and_then(|k| self.brace_initializer(k)) {
                    Some(node) => node,
                    None => self.expression(0)?,
                };
                if opts.trace_names {
                    arg = arg.with(
                        "trace_name",
                        self.trace_argument_name(&first, self.current()),
                    );
                }
                args.push(arg);
            }
            self.soft_newlines();
            if !self.accept(",") {
                break;
            }
            self.newlines();
        }
        self.expect(closing)?;
        self.group_depth -= 1;
        Ok((args, kwargs))
    }
    fn trace_argument_name(&self, first: &Token, after: &Token) -> String {
        let mut parts = vec![];
        for row in first.line..=after.line {
            let Some(line) = self.lines.get(row - 1) else {
                break;
            };
            let start = if row == first.line {
                first.column - 1
            } else {
                0
            };
            let end = if row == after.line {
                after.column - 1
            } else {
                usize::MAX
            };
            let text: String = line
                .chars()
                .skip(start)
                .take(end.saturating_sub(start))
                .collect();
            let part = text.trim_matches(crate::mask::is_space);
            if !part.is_empty() {
                parts.push(part.to_owned())
            }
        }
        parts.join(" ")
    }
    fn brace_initializer(&mut self, kind: &str) -> Option<Node> {
        if self.text() != "{" {
            return None;
        }
        let mark = self.mark();
        let opening = self.take();
        self.group_depth += 1;
        let args = self.nested(|p| {
            let mut parts = vec![];
            p.soft_newlines();
            while p.text() != "}" {
                let nested = if kind == "direct_init" {
                    p.brace_initializer(kind)
                } else {
                    None
                };
                parts.push(match nested {
                    Some(n) => n,
                    None => p.expression(0)?,
                });
                p.soft_newlines();
                if !p.accept(",") {
                    break;
                }
                p.newlines()
            }
            p.expect("}")?;
            Ok(parts)
        });
        match args {
            Ok(v) => {
                self.group_depth = mark.1;
                Some(
                    Node::new(kind, opening)
                        .with_value((kind == "direct_init").then_some("{"))
                        .with_children(v),
                )
            }
            Err(_) => {
                self.restore(mark);
                None
            }
        }
    }
    // The C++ lexer splits dots that could also begin a range. Recognize
    // joined tokens at an argument boundary without changing token indices.
    fn call_ellipsis(&self, pos: usize) -> Option<(Token, usize)> {
        let token = self.at(pos);
        if token.text == "..." {
            return Some((token.clone(), 1));
        }
        if self.native_layout.is_some()
            && token.text == ".."
            && self.at(pos + 1).text == "."
            && Self::joined(token, self.at(pos + 1))
        {
            return Some((
                Token::new("...", "...", token.line, token.column, token.indent),
                2,
            ));
        }
        None
    }

    pub(super) fn named_call_spread(&mut self, callee: &Token) -> Result<Option<Node>, KumaError> {
        if !self.has_ellipsis {
            return Ok(None);
        }
        let mut depth = 0isize;
        let mut boundary = true;
        for pos in self.position + 1..self.tokens.len() {
            let t = self.at(pos);
            if t.kind == "EOF" || depth == 0 && matches!(t.text.as_str(), ")" | ";" | "}") {
                break;
            }
            if t.kind == "NEWLINE" {
                continue;
            }
            if let Some((start, _)) = (depth == 0 && boundary)
                .then(|| self.call_ellipsis(pos))
                .flatten()
            {
                if !self.allow_call_spread {
                    return Err(KumaError::new(
                        "関数の引数の ... は純Kumaまたは対応する標準混在Kumaで使ってください",
                        start,
                    )
                    .with_code("KUMA_CALL_SPREAD"));
                }
                let (args, kwargs) = self.arguments(Arguments {
                    spread_callee: Some(&callee.text),
                    ..Default::default()
                })?;
                return Ok(Some(
                    Node::new("call_spread", start)
                        .with_value(callee.text.clone())
                        .with_children(args)
                        .with("callee_token", callee.clone())
                        .with("kwargs", kwargs),
                ));
            }
            match t.text.as_str() {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth -= 1,
                _ => {}
            }
            boundary = depth == 0 && t.text == ",";
        }
        Ok(None)
    }
}
