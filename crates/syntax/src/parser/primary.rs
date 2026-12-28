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
            let name = self.identifier()?;
            let Some(header) = std_header(&name.text) else {
                return Err(
                    KumaError::new("この標準関数は cpp の中で呼び出してください", name)
                        .with_code("KUMA_V2_CPP"),
                );
            };
            types::require_std_header(&name, header, &self.standard_headers)?;
            return self.simple_call("std_call", name);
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
                .all(|c| c.is_ascii_alphanumeric() || "_,<>() \t".contains(c))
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
