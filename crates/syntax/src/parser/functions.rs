//! Function and arrow parameters, including tuple bindings.

use super::*;

impl Parser {
    pub(super) fn parenthesized_lambda(&self) -> bool {
        self.matching_paren()
            .and_then(|end| self.tokens.get(end + 1))
            .is_some_and(|after| after.text == "=>")
    }

    fn parameter_type_head(&self) -> bool {
        let ty = self.current().text.as_str();
        self.known_type(ty)
            || matches!(
                ty,
                "(" | "deque"
                    | "bitset"
                    | "max_heap"
                    | "min_heap"
                    | "coordinate_compressor"
                    | "range_fenwick"
                    | "fenwick"
                    | "union_find"
                    | "dfs_result"
            )
            || self.standard_type_head(0)
            || self.point_type_head()
            || (!self.cpp && ty == "random_engine")
            || (!self.cpp
                && matches!(
                    ty,
                    "segment_tree"
                        | "disjoint_sparse_table"
                        | "sliding_window_aggregation"
                        | "sparse_table"
                        | "subset_sum_counter"
                        | "lazy_segment_tree"
                )
                && self.peek(1).text == "<")
            || self.queue_stack_type_head(self.current(), self.peek(1))
    }

    fn named_parameter(&mut self, typed: bool) -> Result<Value, KumaError> {
        let readonly = self.accept("const");
        let mut annotation = None;
        if self.parameter_type_head() {
            let ty = self.type_name()?;
            self.soft_newlines();
            let reference = self.accept("&");
            if (reference || readonly) && ty == "auto" {
                return Err(self.err("参照引数には型を明示してください"));
            }
            if readonly && !reference {
                return Err(self.err("const 引数は const T& と書いてください"));
            }
            if reference {
                let prefix = if readonly { "const " } else { "" };
                annotation = Some(format!("{prefix}{ty}&"));
            } else if ty != "auto" {
                annotation = Some(ty);
            }
        } else if typed || readonly {
            return Err(self.err("通常関数の引数には型が必要です"));
        }
        let name = self.identifier()?;
        if typed && annotation.is_none() {
            return Err(KumaError::new("通常関数の引数型は省略できません", name));
        }
        Ok(Value::Tuple(vec![name.text.into(), annotation.into()]))
    }

    pub(super) fn parameters(
        &mut self,
        typed: bool,
        mut patterns: Option<&mut BTreeMap<usize, Value>>,
    ) -> Result<Vec<Value>, KumaError> {
        if self.native_layout.is_some() {
            return self.cpp_parameters(typed, patterns);
        }
        self.expect("(")?;
        self.group_depth += 1;
        self.soft_newlines();
        let mut params = Vec::new();
        while self.current().text != ")" {
            let parameter = match patterns.as_deref_mut() {
                Some(slots) => match self.arrow_binding_parameter()? {
                    Some(pattern) => {
                        slots.insert(params.len(), pattern.into());
                        Value::Tuple(vec!["".into(), Value::Null])
                    }
                    None => self.named_parameter(typed)?,
                },
                None => self.named_parameter(typed)?,
            };
            params.push(parameter);
            self.soft_newlines();
            if !self.accept(",") {
                break;
            }
            self.newlines();
        }
        self.expect(")")?;
        self.group_depth -= 1;
        Ok(params)
    }

    pub(super) fn function_body(
        &mut self,
        start: Token,
        name: Token,
        params: Vec<Value>,
        result: Option<String>,
    ) -> Result<Node, KumaError> {
        if result.as_deref() == Some("auto") {
            return Err(KumaError::new("通常関数の戻り値型は明示してください", name));
        }
        self.bare_functions.insert(name.text.clone());
        let signature = self.native_layout.is_some().then(|| self.current().clone());
        let prior = self.chain_comparisons;
        self.chain_comparisons |=
            signature.is_some() && matches!(start.text.as_str(), "fn" | "def");
        self.lambda_depth += 1;
        let body = self.block(&start);
        self.lambda_depth -= 1;
        self.chain_comparisons = prior;
        let mut result_node = Node::spelled("function", name)
            .with("params", params)
            .with("result", result)
            .with("body", body?)
            .with("syntax", start.text);
        if let Some(token) = signature {
            result_node = result_node.with("kuma_signature_end", token);
        }
        Ok(result_node)
    }

    pub(super) fn arrow_binding_parameter(&mut self) -> Result<Option<Node>, KumaError> {
        let token = self.current().clone();
        if token.text == "ref" && self.peek(1).text == "(" {
            if self.cpp {
                return Err(
                    KumaError::new("混在モードのアロー分割引数に ref は使えません", token)
                        .with_code("KUMA_BORROW"),
                );
            }
            self.take();
            let pattern = self.arrow_binding_parameter()?.ok_or_else(|| {
                KumaError::new("ref のアロー引数は ref (x, y) と書いてください", token)
                    .with_code("KUMA_BORROW")
            })?;
            return Ok(Some(pattern.with("reference", true)));
        }
        if token.text == "[" {
            return Err(KumaError::new(
                "分割引数は ((f, s)) => ... と書いてください",
                token,
            ));
        }
        if token.text != "(" {
            return Ok(None);
        }
        // A trailing name denotes a tuple *type*, not a binding pattern.
        let Some(end) = self.matching_paren() else {
            return Ok(None);
        };
        let after = self.tokens[end + 1..]
            .iter()
            .find(|token| token.kind != "NEWLINE");
        if !after.is_some_and(|token| matches!(token.text.as_str(), ")" | ",")) {
            return Ok(None);
        }
        self.expect("(")?;
        self.group_depth += 1;
        let pattern = self.binding_pattern(false)?;
        self.expect(")")?;
        self.group_depth -= 1;
        if pattern.kind != "bind_tuple" {
            return Err(KumaError::new(
                "分割引数は ((f, s)) のように名前を2つ以上並べてください",
                token,
            ));
        }
        Ok(Some(pattern))
    }

    pub(super) fn lambda_parameters(&mut self) -> Result<Node, KumaError> {
        let start = self.current().clone();
        let mut patterns = BTreeMap::new();
        let parameters = self.parameters(false, Some(&mut patterns))?;
        if !patterns.is_empty() {
            check_pattern_names(&parameters, &patterns)?;
        }
        self.expect("=>")?;
        let single = parameters.len() == 1;
        let mut result = self.lambda_body(start, parameters)?;
        if single
            && patterns
                .get(&0)
                .and_then(Value::as_node)
                .is_some_and(|node| node.children.iter().all(|child| child.kind == "bind_name"))
        {
            if let Some(pattern) = patterns.remove(&0) {
                result = result.with("param_pattern", pattern);
            }
        } else if !patterns.is_empty() {
            result = result.with("param_patterns", Value::Indices(patterns));
        }
        Ok(result)
    }

    pub(super) fn lambda_body(
        &mut self,
        start: Token,
        parameters: Vec<Value>,
    ) -> Result<Node, KumaError> {
        let saved = self.chain_comparisons;
        self.chain_comparisons |= self.native_layout.is_some();
        let result = self.read_lambda_body(start, parameters);
        self.chain_comparisons = saved;
        result
    }
    fn read_lambda_body(
        &mut self,
        start: Token,
        parameters: Vec<Value>,
    ) -> Result<Node, KumaError> {
        if self.current().text == "{" || self.current().kind == "NEWLINE" {
            let enclosing = std::mem::take(&mut self.group_depth);
            self.lambda_depth += 1;
            let body = self.block(&start);
            self.group_depth = enclosing;
            self.lambda_depth -= 1;
            return Ok(Node::new("lambda", start)
                .with("params", parameters)
                .with("body", body?));
        }
        let value = self.expression(0)?;
        Ok(Node::new("lambda", start)
            .with_children(vec![value])
            .with("params", parameters)
            .with("expression", true))
    }
}

fn check_pattern_names(
    parameters: &[Value],
    patterns: &BTreeMap<usize, Value>,
) -> Result<(), KumaError> {
    // Register ordinary names first, including those after a destructured slot.
    let mut names = BTreeSet::new();
    for parameter in parameters {
        if let Value::Tuple(pair) = parameter {
            if let Some(name) = pair
                .first()
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                names.insert(name);
            }
        }
    }
    let mut pending: Vec<_> = patterns.values().rev().filter_map(Value::as_node).collect();
    while let Some(pattern) = pending.pop() {
        if pattern.kind != "bind_name" {
            pending.extend(pattern.children.iter().rev());
            continue;
        }
        let name = pattern.token.text.as_str();
        if !names.insert(name) {
            return Err(KumaError::new(
                "アロー関数の分割引数名が重複しています",
                pattern.token.clone(),
            ));
        }
        if name.starts_with("kuma_gen_") {
            return Err(KumaError::new(
                "アロー関数の分割引数には内部名を使えません",
                pattern.token.clone(),
            ));
        }
    }
    Ok(())
}
