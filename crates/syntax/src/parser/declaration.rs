use super::*;
impl Parser {
    fn direct_parens(&self, family: &str) -> bool {
        direct_scalar(family)
            || family.starts_with("atcoder::")
            || names::DIRECT_BRACES.contains(&family)
            || self.record_types.contains(family)
    }

    pub(super) fn binding_initializer(
        &mut self,
        label: &str,
        source: &str,
    ) -> Result<Node, KumaError> {
        let opening = self.current().clone();
        if matches!(self.text(), "(" | "{") {
            let (mut args, kwargs) = self.arguments(Arguments {
                opening: Some(&opening.text),
                ..Default::default()
            })?;
            if args.len() != 1 || !kwargs.is_empty() {
                return Err(KumaError::new(
                    format!("{label}には{source}を1つ指定してください"),
                    opening,
                ));
            }
            return Ok(args.remove(0));
        }
        self.require("=", &format!("{label}には{source}を指定してください"))?;
        self.newlines();
        self.rhs(false)
    }
    pub(super) fn try_declaration(
        &mut self,
        start: &Token,
        check_indent: bool,
    ) -> Result<Option<Node>, KumaError> {
        let name = self.text();
        let adaptor = self.queue_stack_type_head(start, self.peek(1));
        let type_arg = self.next(1) == "<"
            && (self.known_type(self.next(2)) || self.next(2) == "(" || self.standard_type_head(2));
        let lazy = !self.cpp && name == "lazy_segment_tree" && type_arg;
        let point = self.point_type_head();
        let container = matches!(name, "deque" | "min_heap" | "max_heap");
        let point_container = !self.cpp
            && container
            && !self.user_types.contains(name)
            && self.next(1) == "<"
            && matches!(self.next(2), "Point" | "Point2" | "Point3")
            && self.next(3) == "<";
        let readonly = self.pure_mode && name == "const" && self.peek(1).kind == "IDENT";
        let ambiguous = name == "(" || adaptor || lazy || point || point_container;
        let template = container
            || !self.cpp
                && matches!(
                    name,
                    "coordinate_compressor"
                        | "fenwick"
                        | "range_fenwick"
                        | "segment_tree"
                        | "disjoint_sparse_table"
                        | "sliding_window_aggregation"
                        | "sparse_table"
                        | "subset_sum_counter"
                );
        if !(ambiguous
            || readonly
            || self.standard_type_head(0)
            || self.known_type(name) && self.next(1) != "("
            || !self.cpp && name == "random_engine" && self.peek(1).kind == "IDENT"
            || name == "bitset"
                && !self.user_types.contains(name)
                && self.next(1) == "<"
                && self.peek(2).kind == "NUMBER"
            || template
                && !self.user_types.contains(name)
                && self.next(1) == "<"
                && (type_arg || self.adaptor_compressor(start, self.position + 2))
            || matches!(
                name,
                "max_heap"
                    | "min_heap"
                    | "coordinate_compressor"
                    | "range_fenwick"
                    | "fenwick"
                    | "union_find"
                    | "dfs_result"
            ) && self.peek(1).kind == "IDENT"
                && (matches!(self.next(2), "=" | "{")
                    || self.pure_mode && name == "union_find" && self.next(2) == "("))
        {
            return Ok(None);
        }
        let mark = self.mark();
        if readonly {
            self.take();
        }
        let ty = match self.type_name() {
            Ok(ty) => ty,
            Err(_) if ambiguous => {
                self.restore(mark);
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        if self.pure_mode && !check_indent {
            self.soft_newlines()
        }
        if self.pure_mode && self.accept("&") {
            let name = self.identifier()?;
            let value = self.binding_initializer("参照の宣言", "参照元")?;
            self.end_statement(&[])?;
            let pattern = Node::spelled("bind_name", name)
                .with("reference", true)
                .with("readonly", readonly);
            return Ok(Some(
                Node::new("ref_declare", start.clone())
                    .with_children(vec![value])
                    .with("pattern", pattern)
                    .with("type", (ty != "auto").then_some(ty)),
            ));
        }
        let spaced = self.pure_mode
            && adaptor
            && self.next(1) == "("
            && !Self::joined(self.at(self.position - 1), self.current());
        if self.current().kind != "IDENT"
            || adaptor && !spaced && !matches!(self.next(1), "=" | "{")
        {
            self.restore(mark);
            return Ok(None);
        }
        let name = self.take();
        if self.text() == "(" {
            // A typed parameter list wins over a direct initializer.
            let trial = self.mark();
            match self.parameters(true, None) {
                Ok(params) => {
                    if readonly {
                        return Err(KumaError::new(
                            "const は変数宣言に指定してください",
                            start.clone(),
                        ));
                    }
                    return self
                        .function_body(start.clone(), name, params, Some(ty))
                        .map(Some);
                }
                Err(_)
                    if self.pure_mode
                        && self.direct_parens(ty.split('<').next().unwrap_or_default()) =>
                {
                    self.restore(trial)
                }
                Err(e) => return Err(e),
            }
        }
        self.typed_declaration(start, name, &ty, readonly).map(Some)
    }
    fn typed_declaration(
        &mut self,
        start: &Token,
        mut name: Token,
        ty: &str,
        readonly: bool,
    ) -> Result<Node, KumaError> {
        let mut nodes = vec![];
        loop {
            let token = if nodes.is_empty() {
                start.clone()
            } else {
                name.clone()
            };
            nodes.push(
                Node::new("declare", token)
                    .with_value(vec![name.text])
                    .with_children(vec![self.typed_initial_value(ty)?])
                    .with("type", (ty != "auto").then_some(ty))
                    .with("readonly", readonly),
            );
            if !self.pure_mode || !self.accept(",") {
                break;
            }
            self.newlines();
            name = self.identifier()?;
        }
        self.end_statement(&[])?;
        Ok(if nodes.len() == 1 {
            nodes.remove(0)
        } else {
            Node::new("declare_group", start.clone()).with_children(nodes)
        })
    }
    pub(super) fn typed_initial_value(&mut self, ty: &str) -> Result<Node, KumaError> {
        let copy_list = self.pure_mode && ty != "auto" && self.accept("=");
        if copy_list {
            self.newlines();
            if self.text() != "{" {
                return self.rhs(true);
            }
        }
        let opening = self.current().clone();
        let family = ty.split('<').next().unwrap_or_default();
        let paren = self.text() == "(" && self.direct_parens(family);
        let listed = self.text() == "{"
            && (family.starts_with("atcoder::")
                || names::DIRECT_BRACES.contains(&family)
                || self.record_types.contains(family))
            || copy_list && direct_scalar(family);
        if self.pure_mode && (paren || listed) {
            let trial = self.mark();
            let rank = if self.pure_v2 && paren {
                ty.strip_prefix("vec<")
                    .and_then(|s| s.strip_suffix('>'))
                    .and_then(|s| s.rsplit_once(','))
                    .filter(|(_, n)| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
            } else {
                None
            };
            let brace_elements = if family == "array"
                || self.record_types.contains(family)
                || listed && names::NESTED_BRACES.contains(&family)
            {
                Some("direct_init")
            } else if listed && names::SEQUENCES.contains(&family) {
                Some("adaptor_init")
            } else {
                None
            };
            let fill = paren && matches!(family, "vec" | "vector" | "deque" | "list");
            let opts = Arguments {
                opening: Some(&opening.text),
                brace_elements,
                fill_index: fill.then_some(rank.and_then(|(_, n)| n.parse().ok()).unwrap_or(1)),
                ..Default::default()
            };
            match self.arguments(opts) {
                Err(_) if copy_list => self.restore(trial),
                Err(e) => return Err(e),
                Ok((args, kwargs)) => {
                    if !kwargs.is_empty() {
                        return Err(KumaError::new(
                            "型付き変数の初期値には位置引数を指定してください",
                            opening,
                        ));
                    }
                    if args.is_empty() {
                        if paren {
                            return Err(KumaError::new(
                                "変数の値初期化には空の {} を使ってください",
                                opening,
                            ));
                        }
                        if ty == "auto" {
                            return Err(KumaError::new(
                                "空の {} で初期化できる具体的な型が必要です",
                                opening,
                            ));
                        }
                        return Ok(Node::new("default_init", opening).with_value(ty));
                    }
                    let form = if listed
                        && matches!(family, "vec" | "vector")
                        && ty.split_once('<').is_some_and(|(_, elem)| {
                            elem.starts_with("atcoder::modint")
                                || elem.starts_with("atcoder::static_modint")
                                || elem.starts_with("atcoder::dynamic_modint")
                        }) {
                        "acl_vector_list"
                    } else {
                        "direct_init"
                    };
                    let mut node = Node::spelled(form, opening).with_children(args);
                    if let Some((element, n)) = rank {
                        node = node.with("types", Value::Tuple(vec![element.into(), n.into()]))
                    }
                    return Ok(node);
                }
            }
        }
        if copy_list {
            return self.rhs(true);
        }
        if self.accept("{") {
            self.newlines();
            if self.text() != "}" && !self.cpp && direct_scalar(ty) {
                self.group_depth += 1;
                let value = self.rhs(false)?;
                self.newlines();
                self.require("}", "波括弧の初期値は1つだけ指定してください")?;
                self.group_depth -= 1;
                return Ok(value);
            }
            self.require("}", "この型の値初期化は空の {} を使ってください")?;
            if matches!(ty, "auto" | "void") {
                return Err(KumaError::new(
                    "空の {} で初期化できる具体的な型が必要です",
                    opening,
                ));
            }
            return Ok(Node::new("default_init", opening).with_value(ty));
        }
        self.require("=", "型付き宣言には初期値が必要です。例: i64 x = 0")?;
        self.newlines();
        self.rhs(self.pure_mode)
    }
}
