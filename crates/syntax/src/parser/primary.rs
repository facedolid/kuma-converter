use super::*;
fn literal_type(t: &Token) -> &'static str {
    match t.kind.as_str() {
        "STRING" => "string",
        "CHAR" => "char",
        "NUMBER" => {
            let lower = t.text.to_ascii_lowercase();
            if !lower.starts_with("0x")
                && !lower.starts_with("0b")
                && (lower.contains(['.', 'e']) || lower.ends_with('f'))
            {
                "f64"
            } else {
                "i64"
            }
        }
        _ => "bool",
    }
}

impl Parser {
    pub(super) fn primary(&mut self) -> Result<Node, KumaError> {
        self.soft_newlines();
        if self.native_layout.is_some() {
            self.reject_ambiguous_local_input()?;
            if let Some(node) = self.cpp_primary()? {
                return Ok(node);
            }
        }
        if self.current().kind == "CPP23_INTEGER" {
            let start = self.take();
            let (anchor, part) = self
                .fragments
                .get(&(start.line, start.column))
                .filter(|(_, p)| p.form() == crate::cpp23::Form::Integer)
                .ok_or_else(|| self.err("C++の整数式と原文の位置が一致しません"))?
                .clone();
            let mut operands = Vec::new();
            while self.current().kind == "CPP23_OPERAND" {
                self.take();
                operands.push(self.expression(0)?);
            }
            if self.current().kind != "CPP23_END" {
                return Err(self.err("C++の整数式が閉じていません"));
            }
            self.take();
            return Ok(Node::new("cpp23_integer", anchor)
                .with_children(operands)
                .with_value(Value::Cpp23(part)));
        }
        if self.write_literal == Some(self.position) {
            let t = self.take();
            return self.parse_interpolation(t);
        }
        if self.text() == "f"
            && matches!(self.peek(1).kind.as_str(), "STRING" | "CHAR")
            && Self::joined(self.current(), self.peek(1))
        {
            self.take();
            let quoted = self.take();
            return self.parse_interpolation(quoted);
        }
        if self.text() == "(" && self.parenthesized_lambda() {
            return self.lambda_parameters();
        }
        if self.pure_v2
            && self.text() == "::"
            && matches!(self.next(1), "std" | "atcoder")
            && self.next(2) == "::"
        {
            self.take();
        }
        if self.pure_v2 && self.text() == "std" && self.standard_type_head(0) {
            return self.standard_init();
        }
        if self.pure_mode
            && self.pure_v2
            && self.standard_headers.contains("ac.hpp")
            && matches!(self.text(), "greater" | "less")
            && !self.user_types.contains(self.text())
            && self.next(1) == "<"
            && self.next(2) == ">"
            && matches!(self.next(3), "{" | "(")
        {
            return self.standard_call();
        }
        let token = self.take();
        if matches!(token.kind.as_str(), "NUMBER" | "STRING" | "CHAR")
            || matches!(token.text.as_str(), "true" | "false")
        {
            let ty = literal_type(&token);
            return Ok(Node::spelled("literal", token).with("type", ty));
        }
        if token.kind != "IDENT" {
            return self.collection(token);
        }
        if self.pure_v2 && token.text == "std" && self.accept("::") {
            return self.standard_call();
        }
        if self.pure_v2 && token.text == "atcoder" && self.accept("::") {
            return self.acl_call();
        }
        if self.pure_mode
            && token.text == "cpp"
            && self.text() == "<"
            && Self::joined(&token, self.current())
            && self.cpp_prefix(&token)
        {
            return self.cpp_region(token, true);
        }
        if self.accept("=>") {
            let params = vec![Value::Tuple(vec![token.text.clone().into(), Value::Null])];
            return self.lambda_body(token, params);
        }
        if self.text() == "<" {
            if let Some(node) = self.contextual_template(&token)? {
                return Ok(node);
            }
        }
        if token.text == "input" {
            let types = if self.accept("<") {
                self.type_arguments_after_open()?
            } else {
                vec![]
            };
            let (args, kwargs) = if self.text() == "(" {
                self.arguments(Default::default())?
            } else {
                Default::default()
            };
            return Ok(Node::spelled("call", token)
                .with_children(args)
                .with("types", types)
                .with("kwargs", kwargs));
        }
        Ok(Node::spelled("name", token))
    }
    fn cpp_prefix(&self, t: &Token) -> bool {
        let Some(line) = self.lines.get(t.line - 1) else {
            return false;
        };
        // Interpolation tokens carry the outer source column, but the
        // subparser holds only the field text. Check the entire prefix at
        // that column before treating the following braces as a C++ region.
        let Some((start, _)) = line.char_indices().nth(t.column - 1) else {
            return false;
        };
        let Some((before, _)) = line[start..]
            .strip_prefix("cpp<")
            .and_then(|rest| rest.split_once('{'))
        else {
            return false;
        };
        let ty = before.trim_end_matches([' ', '\t']);
        ty.len() > 1
            && ty.ends_with('>')
            && ty
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "_,<>() :\t".contains(c))
    }
    pub(super) fn cpp_region(&mut self, start: Token, expression: bool) -> Result<Node, KumaError> {
        let ty = if expression {
            self.expect("<")?;
            let ty = self.type_name()?;
            self.close_type_arguments()?;
            Some(ty)
        } else {
            None
        };
        self.expect("{")?;
        self.newlines();
        let mut refs = vec![];
        while !self.accept("}") {
            refs.push(Node::spelled("name", self.identifier()?));
            self.newlines()
        }
        Ok(
            Node::new(if expression { "cpp_expr" } else { "cpp_stmt" }, start)
                .with_value(ty)
                .with_children(refs),
        )
    }
    fn acl_call(&mut self) -> Result<Node, KumaError> {
        let name = self.identifier()?;
        let mut path = name.text.clone();
        if crate::acl::header(&path).is_none() {
            return Err(KumaError::new(
                format!("atcoder::{path} の型や変更対象は未対応です"),
                name,
            )
            .with_code("KUMA_V2_CPP")
            .with_hint("固定ACLのヘッダを明示して cpp { ... } で呼び出せます。"));
        }
        let types = if self.accept("<") {
            match path.as_str() {
                "convolution" | "static_modint" => vec![self.modulus_argument(&path)?],
                "dynamic_modint" => vec![self.modint_id_argument()?],
                _ => {
                    return Err(
                        KumaError::new("このACL呼び出しに型引数は指定できません", name)
                            .with_code("KUMA_V2_CPP"),
                    );
                }
            }
        } else {
            vec![]
        };
        if self.accept("::") {
            let method = self.identifier()?;
            let dynamic = matches!(path.as_str(), "modint" | "dynamic_modint");
            if !(method.text == "mod" && crate::acl::type_header(&path) == Some("modint")
                || dynamic && method.text == "set_mod")
            {
                return Err(
                    KumaError::new("このACL型の静的メソッドは未対応です", method)
                        .with_code("KUMA_V2_CPP"),
                );
            }
            path.push_str("::");
            path.push_str(&method.text);
        }
        let opening = self.current().clone();
        let (args, kwargs) = self.arguments(Arguments {
            opening: (opening.text == "{" && crate::acl::type_header(&path).is_some())
                .then_some(opening.text.as_str()),
            ..Default::default()
        })?;
        if !kwargs.is_empty() {
            return Err(
                KumaError::new("ACLには位置引数を渡してください", name).with_code("KUMA_V2_CPP")
            );
        }
        Ok(Node::new("acl_call", name)
            .with_value(path)
            .with_children(args)
            .with("types", types))
    }
    fn standard_init(&mut self) -> Result<Node, KumaError> {
        let name = self.peek(2).clone();
        let spelling = if matches!(name.text.as_str(), "pair" | "vector" | "tuple" | "array")
            && matches!(self.next(3), "(" | "{")
        {
            self.position += 3;
            name.text.clone()
        } else {
            self.type_name()?
        };
        let mut braced = self.text() == "{";
        let (mut args, kwargs) = self.arguments(Arguments {
            opening: braced.then_some("{"),
            brace_elements: (braced || self.pure_v2).then_some("direct_init"),
            ..Default::default()
        })?;
        if !kwargs.is_empty() {
            return Err(
                KumaError::new("標準型の初期値には位置引数を指定してください", name)
                    .with_code("KUMA_V2_CPP"),
            );
        }
        // The single list initializes the container itself. For queue and
        // stack the list instead constructs their underlying deque.
        if !braced
            && args.len() == 1
            && args[0].kind == "direct_init"
            && !matches!(name.text.as_str(), "queue" | "stack")
        {
            args = args.remove(0).children;
            braced = true;
        }
        Ok(Node::new("std_init", name)
            .with_value(spelling)
            .with_children(args)
            .with("braced", braced))
    }
    fn standard_call(&mut self) -> Result<Node, KumaError> {
        let ranges = self.text() == "ranges" && self.next(1) == "::";
        if ranges {
            self.position += 2;
        }
        let name = self.identifier()?;
        let path = if ranges {
            format!("ranges::{}", name.text)
        } else {
            name.text.clone()
        };
        if crate::standard::function(&path).is_none() {
            return Err(KumaError::new(
                format!("std::{path} の戻り値と変更対象をKumaで検査できません"),
                name,
            )
            .with_code("KUMA_V2_CPP")
            .with_hint("C++の式は cpp<T>{...}、文は cpp { ... } に書いてください。"));
        }
        let types = if self.accept("<") {
            if path == "get" {
                let index = self.take();
                if index.kind != "NUMBER" || !index.text.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(KumaError::new(
                        "std::get<I> の I は0始まりの整数にしてください",
                        index,
                    )
                    .with_code("KUMA_V2_CPP"));
                }
                self.close_type_arguments()?;
                Some(vec![index.text])
            } else if self.accept(">") {
                Some(Vec::new())
            } else {
                Some(self.type_arguments_after_open()?)
            }
        } else {
            None
        };
        let (args, kwargs) = if matches!(path.as_str(), "less" | "greater" | "plus" | "multiplies")
            && self.accept("{")
        {
            self.expect("}")?;
            Default::default()
        } else {
            self.arguments(Arguments::default())?
        };
        if !kwargs.is_empty() {
            return Err(KumaError::new("標準C++には位置引数を渡してください", name)
                .with_code("KUMA_V2_CPP"));
        }
        let node = Node::new("std_call", name)
            .with_value(path)
            .with_children(args)
            .with("kwargs", kwargs);
        Ok(if let Some(types) = types {
            node.with("types", types)
        } else {
            node
        })
    }
    fn simple_call(&mut self, kind: &str, name: Token) -> Result<Node, KumaError> {
        let (args, kwargs) = self.arguments(Arguments::default())?;
        Ok(Node::spelled(kind, name)
            .with_children(args)
            .with("kwargs", kwargs))
    }
    fn contextual_template(&mut self, t: &Token) -> Result<Option<Node>, KumaError> {
        let name = t.text.as_str();
        if !self.cpp {
            if matches!(name, "scan" | "in" | "in_tuple" | "in_rows")
                && self.next(1) == ">"
                && self.next(2) == "("
            {
                self.position += 2;
                return self.simple_call("call", t.clone()).map(Some);
            }
            if name == "between" && matches!(self.next(1), "true" | "false") {
                let single = self.next(2) == ">" && self.next(3) == "(";
                let double = self.next(2) == ","
                    && matches!(self.next(3), "true" | "false")
                    && self.next(4) == ">"
                    && self.next(5) == "(";
                if single || double {
                    let edges = Value::Tuple(vec![
                        self.next(1).into(),
                        if double { self.next(3) } else { "true" }.into(),
                    ]);
                    self.position += if single { 3 } else { 5 };
                    return Ok(Some(
                        self.simple_call("call", t.clone())?
                            .with("interval_endpoints", edges),
                    ));
                }
            }
            if self.peek(1).kind == "NUMBER" && self.next(2) == ">" && self.next(3) == "(" {
                if matches!(name, "all_adjacent" | "any_adjacent" | "filter_adjacent") {
                    self.take();
                    let width = self.take();
                    self.take();
                    let mut node = self.simple_call("call", t.clone())?;
                    node.children.insert(
                        node.children.len().min(1),
                        Node::spelled("literal", width).with("type", "i64"),
                    );
                    return Ok(Some(node));
                }
                if name == "convolution" {
                    self.take();
                    let modulus = self.modulus_argument(name)?;
                    return Ok(Some(
                        self.simple_call("call", t.clone())?
                            .with("modulus", modulus),
                    ));
                }
            }
            if matches!(
                name,
                "array" | "in_array" | "modint" | "dynamic_modint" | "set_mod"
            ) {
                self.take();
                let types = match name {
                    "array" | "in_array" => {
                        let (element, n) = self.array_type_arguments("array の長さ")?;
                        vec![element, n]
                    }
                    "modint" => vec![self.modulus_argument("modint")?],
                    _ => vec![self.modint_id_argument()?],
                };
                return Ok(Some(
                    self.simple_call("call", t.clone())?.with("types", types),
                ));
            }
        }
        let queue = self.queue_stack_type_head(t, self.current());
        let point = !self.cpp
            && matches!(name, "Point" | "Point2" | "Point3")
            && !self.user_types.contains(name)
            && scalar(self.next(1));
        if queue || point {
            let mark = self.mark();
            self.take();
            let trial = if point {
                self.point_type_arguments(name)
            } else {
                self.type_arguments_after_open()
            };
            if let Ok(types) = trial {
                let known = types.first().is_some_and(|s| {
                    scalar(s)
                        || matches!(s.as_str(), "mint998244353" | "mint1000000007" | "long long")
                        || s.contains('<')
                });
                if self.text() == "(" && (point || known || self.next(1) == ")") {
                    return Ok(Some(
                        self.simple_call("call", t.clone())?.with("types", types),
                    ));
                }
            }
            self.restore(mark)
        }
        let checked = !self.cpp
            && names::TYPED_CALLS.contains(&name)
            && (self.known_type(self.next(1))
                || matches!(self.next(1), "(" | "Point" | "Point2" | "Point3")
                || self.standard_type_head(1)
                || self.adaptor_compressor(t, self.position + 1)
                || matches!(name, "split_into" | "getline_into")
                    && matches!(
                        self.next(1),
                        "queue" | "stack" | "deque" | "min_heap" | "max_heap"
                    ));
        if checked
            || matches!(name, "set" | "dict" | "map" | "pair")
            || !self.cpp
                && matches!(
                    name,
                    "range_min_static"
                        | "wavelet_matrix"
                        | "weighted_wavelet_matrix"
                        | "fenwick"
                        | "range_fenwick"
                        | "segment_tree"
                        | "range_add_range_sum"
                        | "range_add_range_min"
                        | "range_add_range_max"
                        | "range_assign_range_min"
                        | "range_assign_range_sum"
                        | "disjoint_sparse_table"
                        | "sliding_window_aggregation"
                        | "sparse_table"
                        | "subset_sum_counter"
                )
        {
            self.take();
            let vec = self.pure_v2 && name == "vec";
            let types = if vec {
                self.vec_type_arguments()?
            } else {
                self.type_arguments_after_open()?
            };
            if checked && self.text() == "(" {
                if let Some(node) = self.named_call_spread(t)? {
                    return Ok(Some(node.with("types", types)));
                }
            }
            let fill = self.pure_mode && matches!(name, "vec" | "vector" | "deque" | "list");
            let rank = if vec {
                types.get(1).and_then(|s| s.parse().ok()).unwrap_or(1)
            } else {
                1
            };
            let (args, kwargs) = self.arguments(Arguments {
                fill_index: fill.then_some(rank),
                ..Default::default()
            })?;
            return Ok(Some(
                Node::spelled("call", t.clone())
                    .with_children(args)
                    .with("types", types)
                    .with("kwargs", kwargs),
            ));
        }
        if name == "bitset" {
            self.take();
            let width = self.bitset_width_literal(t)?;
            let (args, kwargs) = self.arguments(Default::default())?;
            if !self.pure_mode && (!args.is_empty() || !kwargs.is_empty()) {
                return Err(KumaError::new("bitset<N>() と書いてください", t.clone()));
            }
            return Ok(Some(
                Node::spelled("call", t.clone())
                    .with_children(args)
                    .with("types", vec![width])
                    .with("kwargs", kwargs),
            ));
        }
        Ok(None)
    }
}
