use super::{Checker, ExpressionInfo, Result};
use crate::{
    Diagnostic, Type, builtin, call,
    infer::{self, Extrema},
    input, literal, output, parse_type,
    program::{Expr, ExprKind as E},
    range,
    scope::Scope,
    unary,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn expr(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        self.expr_with_copy(scope, node, hint, None, protected)
    }

    // A single direct initializer can be either the first field or a copy of
    // the complete aggregate. Only conditional branches inherit this choice.
    pub(super) fn expr_with_copy(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        copy_type: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let E::Resolved(v) = &node.kind {
            return Ok(v.0.as_ref().clone());
        }
        let value = self
            .checked(scope, node, hint, copy_type, protected)
            .map_err(|e| e.at(node.site))?;
        self.record(node, &value);
        Ok(value)
    }

    pub(super) fn record(&mut self, node: &Expr<'_>, value: &Value) {
        if self.probing {
            return;
        }
        let callee = match &node.kind {
            E::Trace(_) => Some(
                self.functions
                    .get("trace")
                    .map_or_else(|| "trace".to_owned(), |f| f.signature.code.clone()),
            ),
            E::Acl { name, .. } => Some(format!("atcoder::{name}")),
            E::StandardInit { ty, .. } => Some(format!("std::{ty}")),
            E::Standard(name) | E::StandardTemplate { name, .. } => Some(format!("std::{name}")),
            E::CallSpread { name, .. }
            | E::KeywordCall { name, .. }
            | E::TypedOptions { name, .. } => Some((*name).to_owned()),
            E::InputOptions { .. } => Some("input".to_owned()),
            E::RangeSum { .. } => Some("range_sum".to_owned()),
            E::Call {
                name,
                method: false,
                ..
            } => Some(
                self.functions
                    .get(name)
                    .map_or_else(|| (*name).to_owned(), |f| f.signature.code.clone()),
            ),
            E::Call {
                name, method: true, ..
            } => Some((*name).to_owned()),
            _ => None,
        };
        self.expressions.push(ExpressionInfo {
            site: node.site,
            ty: value.ty.clone(),
            lvalue: value.lvalue,
            readonly: value.readonly,
            origins: value.origins.clone(),
            callee,
        });
    }

    // Only free calls can use the global built-in catalogue. Methods
    // require a receiver-specific overload table.
    fn unknown_free_call(&self, scope: &Scope, name: &str) -> bool {
        scope.find(name).is_none()
            && !self.records.contains(name)
            && !self.functions.contains_key(name)
            && !super::capture::builtin_name(name)
    }

    fn comparison_chain(
        &mut self,
        scope: &mut Scope,
        operators: &[(&str, crate::Location)],
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        use std::fmt::Write;

        if operators.len() < 2
            || args.len() != operators.len() + 1
            || !operators
                .iter()
                .all(|(op, _)| matches!(*op, "<" | ">" | "<=" | ">="))
        {
            return Err(unsupported("comparison chain"));
        }
        // Resolve every operand before checking pairs. An earlier iterator
        // stays live while subsequent operands are evaluated.
        let mut guarded = protected.clone();
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            let value = self.iterator_operand(scope, arg, &guarded)?;
            if value.ty.is_iterator() {
                guarded.extend(value.origins.iter().cloned());
            }
            values.push(value);
        }
        // Check only types, using the ordinary comparison path. Its discarded
        // temporaries still participate in the converter's fresh-name order.
        for (&(op, site), pair) in operators.iter().zip(values.windows(2)) {
            let comparison = Expr {
                site,
                kind: E::Binary(op),
                args: pair
                    .iter()
                    .map(|v| Expr {
                        site,
                        kind: E::Resolved(crate::program::Resolved(Box::new(Value::new(
                            "",
                            v.ty.clone(),
                        )))),
                        args: vec![],
                    })
                    .collect(),
            };
            self.iterator_binary(scope, &comparison, protected, false)
                .map_err(|e| e.at(site))?;
        }

        // Each comparison guards the next snapshot, so the middle operand
        // is evaluated once and later side effects can be skipped.
        let mut code = String::from("([&]() { ");
        let mut previous: Option<(String, String)> = None;
        for (i, mut value) in values.into_iter().enumerate() {
            if matches!(value.ty.name.as_str(), "u32" | "u64") {
                value = value.convert(&Type::named("i128"), infer::Context::Implicit)?;
            }
            let ty = value.ty.cpp().ok_or_else(|| unsupported(&value.ty.name))?;
            let name = scope.fresh("compare_operand");
            write!(code, "{ty} {name} = ({}); ", value.code).unwrap();
            if let Some((prev, prev_ty)) = previous {
                let op = operators[i - 1].0;
                let comparison = if (prev_ty == "::u128" || ty == "::u128")
                    && prev_ty != "long double"
                    && ty != "long double"
                {
                    format!("::kuma_rt::compare_u128_integers({prev}, {name}) {op} 0")
                } else {
                    format!("{prev} {op} {name}")
                };
                write!(code, "if (!static_cast<bool>({comparison})) return false; ").unwrap();
            }
            previous = Some((name, ty));
        }
        code.push_str("return true; }())");
        Ok(Value::new(code, Type::named("bool")))
    }

    fn checked(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        copy_type: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if super::qualified_acl::handles(scope, n, hint) {
            return self.qualified_acl(scope, n, hint, protected);
        }
        if super::recursion::handles(scope, n, &self.records) {
            return self.recursive_call(scope, n, protected);
        }
        if super::pair_pipeline::handles(scope, n) {
            return self.pair_pipeline(scope, n, protected);
        }
        if super::swag::handles(scope, n) {
            return self.swag(scope, n, hint, protected);
        }
        if let E::Call {
            name: "bitset",
            method: false,
            types,
        }
        | E::TypedOptions {
            name: "bitset",
            method: false,
            types,
            ..
        } = &n.kind
            && !types.is_empty()
        {
            return self.bitset_constructor(scope, n, types, protected);
        }
        if let Some((name, probes)) = super::bitset::method(n)
            && let Some(source) = n.args.first()
            && self.bitset_source(scope, source)
        {
            let owner = self.receiver_with_probes(scope, n, source, protected, probes)?;
            return self.fixed_bitset_method(scope, n, name, owner, protected);
        }
        if super::compressor::handles(scope, n)
            && !matches!(n.kind,E::Call{name,method:false,..}|E::KeywordCall{name,method:false,..} if self.records.contains(name))
        {
            return self.compressor(scope, n, hint, protected);
        }
        if let E::Call {
            name: "swap",
            method,
            ..
        }
        | E::KeywordCall {
            name: "swap",
            method,
            ..
        }
        | E::TypedOptions {
            name: "swap",
            method,
            ..
        } = &n.kind
            && (*method || scope.find("swap").is_none() && !self.records.contains("swap"))
        {
            return self.swap_values(scope, n, *method, protected);
        }
        if let E::Call { name, method, .. } | E::KeywordCall { name, method, .. } = &n.kind
            && super::sequence_write::handles(name, *method)
            && (*method || scope.find(name).is_none())
        {
            return self.write_sequence(scope, n, name, protected);
        }
        if super::map_entries::handles(scope, n) {
            return self.map_entries(scope, n, hint, protected);
        }
        if let E::Call {
            name, method: true, ..
        }
        | E::KeywordCall {
            name, method: true, ..
        } = &n.kind
            && matches!(
                *name,
                "capacity" | "max_size" | "resize" | "assign" | "shrink_to_fit" | "reserve"
            )
            && !super::extra_acl::handles(scope, n, hint)
            && !super::range_tables::handles(scope, n)
        {
            return self.vec_method(scope, n, name, protected);
        }
        if let E::Call {
            name,
            method: false,
            ..
        }
        | E::KeywordCall {
            name,
            method: false,
            ..
        }
        | E::TypedOptions {
            name,
            method: false,
            ..
        } = &n.kind
            && super::read_extra::handles(name)
            && scope.find(name).is_none_or(|s| s.ty.name != "function")
        {
            return self.read_extra(scope, n, protected);
        }
        if super::storage::handles(scope, n) {
            return self.storage(scope, n, hint, copy_type, protected);
        }
        if super::deque_ends::handles(scope, n)
            && !super::sequence_text::handles(scope, n)
            && !super::interval_ops::handles(scope, n)
            && !super::graph_queries::handles(scope, n)
            && !super::range_tables::handles(scope, n)
        {
            return self.deque_end(scope, n, protected);
        }
        if let E::Call {
            name: "chunks",
            method,
            ..
        }
        | E::KeywordCall {
            name: "chunks",
            method,
            ..
        } = n.kind
            && (method || scope.find("chunks").is_none())
        {
            return self.windows(scope, n, None, protected);
        }
        if let E::Call {
            name,
            method: false,
            ..
        }
        | E::KeywordCall {
            name,
            method: false,
            ..
        } = n.kind
            && scope.find(name).is_none()
        {
            if matches!(name, "sum_as" | "product_all" | "product_by") {
                return self.projected_sum_or_group(scope, n, protected);
            }
            if matches!(name, "sum_all" | "count_all") {
                if matches!(n.kind, E::KeywordCall { .. }) {
                    return Err(Diagnostic::new(
                        "この組み込み関数は名前付き引数に対応していません",
                    ));
                }
                if matches!(&n.kind,E::Call{types,..} if !types.is_empty()) {
                    return Err(Diagnostic::new(format!(
                        "{name} の集約元と引数を確認してください"
                    )));
                }
                return self.row_method(scope, n, name, protected);
            }
        }
        if matches!(
            n.kind,
            E::KeywordCall {
                name: "map",
                method: true,
                ..
            }
        ) {
            return Err(Diagnostic::new(
                "map は配列・文字列と1引数の関数を指定してください",
            ));
        }
        if let E::Call { name, method, .. } | E::KeywordCall { name, method, .. } = n.kind
            && (name == "between" || !method && matches!(name, "all_equal" | "any_equal"))
            && (method || scope.find(name).is_none() && !self.records.contains(name))
        {
            return self.compare_values(scope, n, name, protected);
        }
        if let E::Call {
            name, method: true, ..
        }
        | E::KeywordCall {
            name, method: true, ..
        } = n.kind
            && super::search::character_search(name)
        {
            return self.search(scope, n, name, protected);
        }
        if super::lookup_extra::handles(scope, n) {
            return self.lookup_extra(scope, n, hint, protected);
        }
        if super::reduce_extra::handles(scope, n) {
            return self.reduce_extra(scope, n, hint, protected);
        }
        let args = n.args.as_slice();
        if let E::Call {
            name,
            method: false,
            ..
        }
        | E::KeywordCall {
            name,
            method: false,
            ..
        } = &n.kind
            && let Some(diagnostic) = super::api_diagnostic::legacy(name, args.len())
            && scope.find(name).is_none()
            && !self.functions.contains_key(*name)
            && !self.records.contains(name)
        {
            return Err(diagnostic);
        }
        // The parser preserves source labels before names are bound. A visible
        // function or constructor must use the ordinary call path instead.
        let kind = match &n.kind {
            E::Trace(_) if self.records.contains("trace") || scope.find("trace").is_some() => {
                &E::Call {
                    name: "trace",
                    method: false,
                    types: vec![],
                }
            }
            kind => kind,
        };
        match (kind, args) {
            (
                E::KeywordCall {
                    name: "aho_corasick",
                    method: false,
                    ..
                },
                _,
            ) if scope.find("aho_corasick").is_none() => self.automaton(scope, n, protected),
            (
                E::Call {
                    name, method: true, ..
                }
                | E::KeywordCall {
                    name, method: true, ..
                },
                _,
            ) if matches!(
                *name,
                "to_int"
                    | "to_ll"
                    | "to_double"
                    | "to_f64"
                    | "stoi"
                    | "stoll"
                    | "to_num"
                    | "to_string"
            ) =>
            {
                self.scalar_method(scope, n, name, protected)
            }
            (
                E::Call {
                    name: "sort_by_value",
                    method: false,
                    ..
                }
                | E::KeywordCall {
                    name: "sort_by_value",
                    method: false,
                    ..
                },
                _,
            ) if scope.find("sort_by_value").is_none() => self.sort_by_value(scope, n, protected),
            (_, _) if super::sequence_math::handles(scope, n) => {
                self.sequence_math(scope, n, protected)
            }
            (_, _) if super::sequence_text::handles(scope, n) => {
                self.sequence_text(scope, n, hint, protected)
            }
            // In pure v2 bit_ctz is a reserved builtin even if a local
            // declaration uses the same spelling. Subsets and arithmetic
            // functions still resolve user-defined bindings first.
            (
                E::Call {
                    name: "bit_ctz",
                    method: false,
                    ..
                }
                | E::KeywordCall {
                    name: "bit_ctz",
                    method: false,
                    ..
                },
                _,
            ) => self.math_extra_with_hint(scope, n, hint, protected),
            (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }, _)
                if *method && super::rank_value::handles(name) =>
            {
                self.rank_value(scope, n, protected)
            }
            (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }, _)
                if super::partition::handles(name) && (*method || scope.find(name).is_none()) =>
            {
                self.partition(scope, n, name, protected)
            }
            (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }, _)
                if super::collect_values::handles(name)
                    && (*method || scope.find(name).is_none()) =>
            {
                self.collect_values(scope, n, protected)
            }
            (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }, _)
                if super::two_sequences::handles(name)
                    && (*method || scope.find(name).is_none_or(|s| s.ty.name != "function")) =>
            {
                self.two_sequences(scope, n, hint, protected)
            }
            (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }, _)
                if super::reorder::handles(name)
                    && (*name != "merge"
                        || (!*method && matches!(n.kind, E::Call { .. }) && args.len() <= 3))
                    && (*method || scope.find(name).is_none()) =>
            {
                self.reorder(scope, n, protected)
            }
            (
                E::Call {
                    name: "argsort",
                    method,
                    ..
                }
                | E::KeywordCall {
                    name: "argsort",
                    method,
                    ..
                },
                _,
            ) if *method || scope.find("argsort").is_none() => self.argsort(scope, n, protected),
            (E::CallSpread { name, .. }, _) => self.spread_args(scope, n, name, protected),
            (E::InputOptions { .. }, _) => self.read_options(scope, n, hint),
            (
                E::KeywordCall {
                    name: "get" | "set" | "prod",
                    method: true,
                    ..
                },
                [base, ..],
            ) if matches!(
                super::extra_acl::family(scope, base),
                Some("segment_tree" | "make_sum_segtree")
            ) =>
            {
                self.segment_access(scope, n, protected)
            }
            (
                E::KeywordCall {
                    name: name @ ("print" | "debug"),
                    method: false,
                    keywords,
                },
                _,
            ) if scope.find(name).is_none() => {
                self.print_options(scope, n, *name == "debug", keywords, protected)
            }
            (
                E::KeywordCall {
                    name: name @ ("rd_line" | "rd_line_raw" | "GETLINE"),
                    method: false,
                    ..
                },
                _,
            ) if scope.find(name).is_none() => Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            )),
            (
                E::KeywordCall {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if output::alias_name(name) && scope.find(name).is_none() => Err(Diagnostic::new(
                format!("{name} には位置引数を指定してください"),
            )),
            (
                E::KeywordCall {
                    name: name @ ("popv" | "popb"),
                    method: false,
                    ..
                },
                _,
            ) if scope.find(name).is_none() => Err(Diagnostic::new(format!(
                "{name}(変更可能なコンテナ) と書いてください"
            ))),
            (
                E::KeywordCall {
                    name: name @ ("front" | "back" | "pop_front" | "pop_back" | "popv" | "popb"),
                    method: true,
                    ..
                },
                [base, ..],
            ) => {
                let extra = u64::from(matches!(*name, "front" | "back" | "popv"));
                let receiver = self.receiver_with_probes(scope, n, base, protected, extra)?;
                self.list_end(scope, n, &receiver, protected)
            }
            (
                E::Call {
                    name, method: true, ..
                }
                | E::KeywordCall {
                    name, method: true, ..
                },
                _,
            ) if super::edit::range_method(name) => self.range_edit(scope, n, name, protected),
            (
                E::KeywordCall {
                    name: "sliced",
                    method,
                    ..
                },
                _,
            ) if *method || scope.find("sliced").is_none() => {
                self.sliced(scope, n, hint, protected)
            }
            (
                E::Call {
                    name, method: true, ..
                }
                | E::KeywordCall {
                    name, method: true, ..
                },
                _,
            ) if super::edit::indexed(name) && !super::sequence_index::handles(scope, n) => {
                self.indexed_edit(scope, n, name, protected)
            }
            (_, _) if super::sequence_index::handles(scope, n) => {
                self.sequence_index(scope, n, hint, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::sequence_dp::handles(scope, n) =>
            {
                self.sequence_dp(scope, n, hint, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::delta_ops::handles(scope, n) =>
            {
                self.delta_ops(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::random_ops::handles(scope, n) =>
            {
                self.random_ops(scope, n, protected)
            }
            (
                E::KeywordCall {
                    name,
                    method: false,
                    ..
                }
                | E::TypedOptions {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if super::pair_counts::handles(name) => self.pair_counts(scope, n, protected),
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::interval_ops::handles(scope, n) =>
            {
                self.interval_ops(scope, n, hint, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::list_transfer::handles(scope, n) =>
            {
                self.list_transfer(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::matrix_ops::handles(scope, n) =>
            {
                self.matrix_ops(scope, n, protected)
            }
            (E::KeywordCall { name, method, .. }, _)
                if super::distinct::handles(name, *method)
                    && (*method || scope.find(name).is_none()) =>
            {
                self.distinct(scope, n, name, hint, protected)
            }
            (_, _) if super::sorted_list::handles(scope, n) => {
                self.sorted_list(scope, n, protected)
            }
            (E::KeywordCall { name, method, .. }, _)
                if super::removal::handles(name, *method)
                    && (*method || scope.find(name).is_none()) =>
            {
                self.removal(scope, n, name, hint, protected)
            }
            (E::KeywordCall { name, method, .. }, _)
                if matches!(
                    *name,
                    "find" | "rfind" | "find_idx" | "rfind_idx" | "find_last_idx"
                ) && (*method || scope.find(name).is_none()) =>
            {
                self.search(scope, n, name, protected)
            }
            (E::KeywordCall { name, method, .. }, _)
                if (matches!(*name, "zip" | "zip_view")
                    || !*method && matches!(*name, "zip_strict" | "zip_longest" | "product"))
                    && (*method || scope.find(name).is_none()) =>
            {
                self.zip(scope, n, hint, protected)
            }
            (E::KeywordCall { name, method, .. }, _)
                if (matches!(*name, "sort" | "stable_sort" | "sorted" | "sorted_by")
                    || *method && *name == "sort_by")
                    && (*method || scope.find(name).is_none())
                    && !super::dispatch_sequence::handles(scope, n) =>
            {
                self.vec_method(scope, n, name, protected)
            }
            (
                E::KeywordCall {
                    name: "graph_from_edges",
                    method: false,
                    ..
                }
                | E::TypedOptions {
                    name: "graph_from_edges",
                    method: false,
                    ..
                },
                _,
            ) if scope.find("graph_from_edges").is_none() => {
                self.graph_from_edges(scope, n, hint, protected)
            }
            (
                E::KeywordCall {
                    name: "graph",
                    method: false,
                    ..
                },
                _,
            ) if scope.find("graph").is_none() => {
                self.construct_graph(scope, n, &[], hint, protected)
            }
            (
                E::TypedOptions {
                    name: "graph",
                    method: false,
                    types,
                    ..
                },
                _,
            ) if scope.find("graph").is_none() => {
                self.construct_graph(scope, n, types, hint, protected)
            }
            (
                E::Call {
                    name: name @ ("reset" | "emplace"),
                    method: true,
                    ..
                }
                | E::KeywordCall {
                    name: name @ ("reset" | "emplace"),
                    method: true,
                    ..
                },
                [base, ..],
            ) => {
                let receiver = self.receiver(scope, n, base, protected)?;
                if receiver.ty.name == "optional" {
                    return self.optional_mutation(scope, n, name, receiver, protected);
                }
                if *name == "reset" && receiver.ty.name == "bitset" {
                    return self.bitset_reset(scope, n, receiver, protected);
                }
                if *name == "emplace" && super::adaptors::handles(&receiver.ty.name) {
                    return self.adaptor_method(scope, n, &receiver, protected);
                }
                if matches!(n.kind, E::KeywordCall { .. }) {
                    return Err(Diagnostic::new(
                        "この組み込み関数は名前付き引数に対応していません",
                    ));
                }
                for arg in &args[1..] {
                    self.expr(scope, arg, None, protected)?.ty.owned(false)?;
                }
                Err(
                    Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                        .with_code("KUMA_API"),
                )
            }
            (
                E::KeywordCall {
                    name: "push",
                    method: true,
                    ..
                },
                [base, ..],
            ) => {
                let receiver = self.receiver(scope, n, base, protected)?;
                if super::adaptors::handles(&receiver.ty.name) {
                    return self.adaptor_method(scope, n, &receiver, protected);
                }
                Err(unsupported("method"))
            }
            (_, _) if super::dispatch_imos::handles(self, scope, n) => {
                self.dispatch_imos(scope, n, hint, protected)
            }
            (E::KeywordCall { .. }, _) if super::matrix::handles(scope, n) => {
                self.matrix(scope, n, hint, protected)
            }
            (
                E::KeywordCall {
                    name: "optional",
                    method: false,
                    ..
                },
                _,
            ) if scope.find("optional").is_none() => self.optional(scope, n, hint, protected),
            (
                E::KeywordCall {
                    name, method: true, ..
                },
                _,
            ) if matches!(*name, "has_value" | "value_or" | "value") => {
                self.optional_member(scope, n, name, protected)
            }
            (E::AclVectorList, _) => {
                let ty = hint
                    .filter(|ty| ty.name == "vec" && ty.args.first().is_some_and(Type::is_modint))
                    .ok_or_else(|| unsupported("ACL vector initializer"))?;
                self.vector_list_with_acl(scope, args, ty, protected, true)
            }
            (E::DirectInit { .. } | E::DefaultInit, _) => {
                if let (E::DirectInit { braced }, Some(ty)) = (&n.kind, hint) {
                    if args.is_empty() && ty.name != "void" {
                        let cpp = ty.cpp().ok_or_else(|| unsupported("initializer type"))?;
                        return Ok(Value::new(
                            format!("std::type_identity_t<{cpp}>{{}}"),
                            ty.clone(),
                        ));
                    }
                    match ty.name.as_str() {
                        kind if super::map_entries::associative(kind) => {
                            return self.direct_associative(scope, n, ty, *braced, protected);
                        }
                        "matrix" => return self.direct_matrix(scope, n, ty, *braced, protected),
                        "union_find" | "weighted_union_find" | "fenwick" | "range_fenwick" => {
                            return self.acl_container(scope, n, hint, protected);
                        }
                        "comb" => return self.math_call(scope, n, hint, protected),
                        "graph" => return self.construct_graph(scope, n, &[], hint, protected),
                        "segment_tree" if args.len() < 3 => {
                            return self.additive_tree(scope, n, &[], hint, protected);
                        }
                        "segment_tree" => {
                            return self.named_segment_tree(scope, n, &[], hint, protected);
                        }
                        "array" => return self.direct_array(scope, n, ty, *braced, protected),
                        kind if *braced
                            && (super::adaptors::handles(kind)
                                || matches!(kind, "deque" | "list" | "setpq")) =>
                        {
                            return self.listed_sequence(scope, n, ty, protected);
                        }
                        "setpq" => return self.storage(scope, n, hint, hint, protected),
                        "deque" | "list" => return self.linear(scope, n, hint, protected),
                        "pair" | "tuple" if args.len() == 1 => {
                            let arg = &args[0];
                            let v = self.expr(scope, arg, hint, protected)?;
                            v.ty.owned(false).map_err(|e| e.at(arg.site))?;
                            return v
                                .convert(ty, infer::Context::Implicit)
                                .map_err(|e| e.at(arg.site));
                        }
                        "pair" => return self.pair(scope, args, &[], hint, protected),
                        "tuple" => {
                            if ty.args.len() != args.len() {
                                return Err(Diagnostic::new(
                                    "タプルの要素数が代入先と一致しません",
                                ));
                            }
                            let fields = args
                                .iter()
                                .zip(&ty.args)
                                .map(|(arg, t)| self.expr(scope, arg, Some(t), protected))
                                .collect::<Result<Vec<_>>>()?;
                            return Value::tuple(scope, fields, hint);
                        }
                        _ if ty.is_modint() => {
                            let [arg] = args else {
                                return Err(Diagnostic::new(
                                    "modint の直接初期化には値を1つ指定してください",
                                ));
                            };
                            let v = self.expr(scope, arg, None, protected)?;
                            if &v.ty == ty {
                                return Ok(v);
                            }
                            if !v.ty.is_integer() {
                                return Err(Diagnostic::new(format!(
                                    "{} の引数は整数にしてください",
                                    ty.name
                                ))
                                .at(arg.site));
                            }
                            let cpp = ty.cpp().ok_or_else(|| unsupported("modint type"))?;
                            return Ok(Value::new(format!("{cpp}({})", v.code), ty.clone()));
                        }
                        _ => {}
                    }
                }
                if hint.is_some_and(|ty| {
                    matches!(
                        ty.name.as_str(),
                        "multimap" | "unordered_map" | "unordered_multimap"
                    )
                }) {
                    return self.map_entries(scope, n, hint, protected);
                }
                if matches!(n.kind, E::DefaultInit)
                    && let Some(ty) = hint.filter(|ty| {
                        matches!(
                            ty.name.as_str(),
                            "bitset"
                                | "deque"
                                | "list"
                                | "set"
                                | "multiset"
                                | "multimap"
                                | "vec"
                                | "dict"
                                | "string"
                                | "coordinate_compressor"
                                | "random_engine"
                                | "functional_graph_info"
                                | "functional_graph_orbit"
                                | "functional_graph_doubling"
                        )
                    })
                {
                    return Ok(Value::new("{}", ty.clone()));
                }
                if hint.is_some_and(|ty| ty.name == "optional") {
                    return self.optional(scope, n, hint, protected);
                }
                if let Some(ty) = hint.filter(|ty| ty.name == "lazy_segment_tree") {
                    return self.direct_lazy(scope, n, ty, protected);
                }
                if hint.is_some_and(|ty| super::adaptors::handles(&ty.name)) {
                    return self.adaptor(scope, n, hint, protected);
                }
                if hint.is_some_and(|ty| matches!(ty.name.as_str(), "imos" | "imos2d")) {
                    return self.dispatch_imos(scope, n, hint, protected);
                }
                if hint.is_some_and(|t| {
                    matches!(
                        t.name.as_str(),
                        "sparse_table" | "disjoint_sparse_table" | "sliding_window_aggregation"
                    )
                }) {
                    return self.range_tables(scope, n, hint, protected);
                }
                if super::extra_acl::handles(scope, n, hint) {
                    return self.extra_acl(scope, n, hint, protected);
                }
                if let Some(ty) = hint.filter(|t| t.name == "Point") {
                    return self.point(scope, args, ty.clone(), protected);
                }
                let Some(ty) = hint else {
                    return Err(unsupported("untyped initializer"));
                };
                if let E::DefaultInit = n.kind {
                    if ty.name == "void" {
                        return Err(Diagnostic::new("void は値初期化できません"));
                    }
                    // The checked annotation supplies the storage type. Special
                    // constructors above must retain their own runtime setup.
                    if ty.is_numeric()
                        || ty.name.starts_with("record:")
                        || matches!(
                            ty.name.as_str(),
                            "bool"
                                | "char"
                                | "pair"
                                | "tuple"
                                | "dfs_result"
                                | "fenwick"
                                | "prefix2d"
                                | "setpq"
                                | "lowest_common_ancestor"
                                | "union_find"
                        )
                    {
                        return Ok(Value::new("{}", ty.clone()));
                    }
                } else if ty.name == "vec" {
                    if matches!(n.kind, E::DirectInit { braced: true }) {
                        return self.vector_list(scope, args, ty, protected);
                    }
                    return self.vector(scope, args, &[], Some(ty), protected);
                } else if matches!(ty.name.as_str(), "pair" | "tuple") {
                    if args.len() != ty.args.len() {
                        return Err(Diagnostic::new("組の要素数を宣言した型に揃えてください"));
                    }
                    let fields = args
                        .iter()
                        .zip(&ty.args)
                        .map(|(arg, target)| {
                            self.expr(scope, arg, Some(target), protected)?
                                .convert(target, infer::Context::Implicit)
                                .map_err(|e| e.at(arg.site))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let cpp = ty
                        .cpp()
                        .ok_or_else(|| unsupported("aggregate initializer"))?;
                    return crate::value::ordered(scope, &fields, ty.clone(), |names| {
                        format!("{cpp}{{{}}}", names.join(", "))
                    });
                } else if let Some(record) = ty.name.strip_prefix("record:") {
                    return self.construct_record(scope, n, record, true, protected);
                } else if ty.is_numeric() || matches!(ty.name.as_str(), "bool" | "char" | "string")
                {
                    // Scalar conversion is applied once by the declaration. A
                    // failed lookup must retain the operand's own source site.
                    let [argument] = args else {
                        return Err(Diagnostic::new(
                            "この型の直接初期化には値を1つ指定してください",
                        ));
                    };
                    return self.expr(scope, argument, Some(ty), protected);
                }
                Err(unsupported("record initializer"))
            }
            (
                E::KeywordCall {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if self.records.contains(name) => {
                self.construct_record(scope, n, name, false, protected)
            }
            (
                E::KeywordCall {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if super::dispatch_matrix::operator(name) => {
                // Binding errors precede keyword validation and argument evaluation.
                let Some(symbol) = scope.find(name) else {
                    return Err(Diagnostic::new(
                        "この組み込み関数は名前付き引数に対応していません",
                    ));
                };
                let callable = symbol.ty.name == "function";
                if !self.closures.named.contains_key(&symbol.code) {
                    scope.record_use(name, n.site);
                }
                if callable {
                    return Err(Diagnostic::new("アロー関数は位置引数だけに対応しています"));
                }
                Err(Diagnostic::new(format!(
                    "{name} は関数として呼び出せません"
                )))
            }
            (
                E::KeywordCall {
                    name: "split" | "split_into" | "getline_into" | "getline_vec",
                    ..
                }
                | E::TypedOptions {
                    name: "split" | "split_into" | "getline_into" | "getline_vec",
                    ..
                },
                _,
            ) => self.split_text(scope, n, protected),
            (
                E::KeywordCall {
                    name,
                    method: false,
                    ..
                }
                | E::TypedOptions {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if super::graph_walk::builtin(name) && scope.find(name).is_some() => {
                let callable = scope.find(name).is_some_and(|s| s.ty.name == "function");
                scope.record_use(name, n.site);
                Err(if callable {
                    Diagnostic::new("通常の関数とアロー関数には位置引数だけを渡してください")
                } else {
                    Diagnostic::new(format!("{name} は関数として呼び出せません"))
                })
            }
            (
                E::KeywordCall {
                    name: "trace",
                    method: false,
                    ..
                },
                _,
            ) => {
                let Some(symbol) = scope.find("trace") else {
                    return Err(Diagnostic::new("trace(...) は位置引数だけに対応しています"));
                };
                let callable = symbol.ty.name == "function";
                // Named functions reject keywords before binding the call.
                if !callable || self.closures.get(&symbol.code).is_some() {
                    scope.record_use("trace", n.site);
                }
                Err(Diagnostic::new(if callable {
                    "アロー関数は位置引数だけに対応しています"
                } else {
                    "trace は関数として呼び出せません"
                }))
            }
            (
                E::KeywordCall {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if scope.find(name).is_some_and(|s| s.ty.name == "function") => {
                if super::math_call::handles(scope, n)
                    || super::math_fold::handles(scope, n)
                    || super::math_extra::handles(scope, n)
                    || super::math_geometry::handles(scope, n)
                    || super::grid_rect::handles(scope, n)
                {
                    scope.record_use(name, n.site);
                }
                Err(Diagnostic::new("アロー関数は位置引数だけに対応しています"))
            }
            (
                E::KeywordCall {
                    name:
                        name @ ("list" | "deque" | "multiset" | "array" | "queue" | "stack" | "min_heap"
                        | "max_heap"),
                    method: false,
                    ..
                },
                _,
            ) if scope.find(name).is_some() => {
                let callable = scope.find(name).is_some_and(|s| s.ty.name == "function");
                scope.record_use(name, n.site);
                Err(if callable {
                    Diagnostic::new("通常の関数とアロー関数には位置引数だけを渡してください")
                } else {
                    Diagnostic::new(format!("{name} は関数として呼び出せません"))
                })
            }
            (
                E::KeywordCall {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if super::adaptors::handles(name) => self.adaptor(scope, n, hint, protected),
            (
                E::TypedOptions {
                    name: "max_heap",
                    method: false,
                    ..
                },
                _,
            ) if scope.find("max_heap").is_none() => self.adaptor(scope, n, hint, protected),
            (
                E::KeywordCall {
                    name: "array" | "in_array",
                    method: false,
                    ..
                },
                _,
            ) => self.array_constructor(scope, n, hint, protected),
            (
                E::KeywordCall {
                    name: "set" | "multiset",
                    method: false,
                    ..
                },
                _,
            ) => self.ordered_set(scope, n, hint, protected),
            (
                E::KeywordCall {
                    name: "list" | "deque",
                    method: false,
                    ..
                },
                _,
            ) => self.linear(scope, n, hint, protected),
            (E::KeywordCall { name, method, .. }, _)
                if super::predicate_index::handles(name)
                    && (*method || scope.find(name).is_none())
                    && !super::dispatch_rectangles::handles(scope, n) =>
            {
                self.predicate_index(scope, n, name, protected)
            }
            (
                E::KeywordCall {
                    name: name @ ("partition_vec" | "sum_by_key"),
                    method,
                    ..
                },
                _,
            ) if *method || scope.find(name).is_none() => self.group_values(scope, n, protected),
            (
                E::KeywordCall {
                    name: "count_by" | "group_by" | "sum_by",
                    ..
                },
                _,
            ) => self.projected_sum_or_group(scope, n, protected),
            (
                E::KeywordCall {
                    name: "enumerate" | "enumerate_view",
                    ..
                },
                _,
            ) => self.enumerate(scope, n, protected),
            (
                E::KeywordCall {
                    name: "reduce" | "some" | "every",
                    ..
                },
                _,
            ) => Err(Diagnostic::new("集約には位置引数を指定してください")),
            (
                E::Call {
                    name: "graphical_print",
                    method: false,
                    types,
                },
                _,
            ) if scope.find("graphical_print").is_none()
                && !self.records.contains("graphical_print") =>
            {
                if !types.is_empty() || args.is_empty() {
                    return Err(Diagnostic::new(
                        "graphical_print には描画する値を位置引数で指定してください",
                    ));
                }
                let values = args
                    .iter()
                    .map(|arg| self.expr(scope, arg, None, protected))
                    .collect::<Result<Vec<_>>>()?;
                output::graphical(scope, args, values)
            }
            (E::Trace(labels), _) => {
                let mut values = Vec::with_capacity(args.len());
                for arg in args {
                    let v = self.expr(scope, arg, None, protected)?;
                    values.push(output::summary(scope, v, true).map_err(|e| e.at(arg.site))?);
                }
                let result = output::trace(
                    scope,
                    &values,
                    labels,
                    self.options.filename,
                    n.site.line,
                    args.iter().all(Expr::pure),
                )?;
                scope.effects.uses_trace = true;
                scope.effects.uses_trace_struct_format |=
                    values.iter().any(|v| self.records.describes(&v.ty, true));
                Ok(result)
            }
            (E::Interpolated(parts), _) => {
                let values = args
                    .iter()
                    .map(|arg| self.expr(scope, arg, None, protected))
                    .collect::<Result<Vec<_>>>()?;
                parts.emit(&values)
            }
            (E::KeywordCall { name, method, .. }, _)
                if super::local_templates::handles(name, *method) =>
            {
                self.local_template(scope, n, hint, protected)
            }
            (
                E::KeywordCall {
                    name: "same",
                    method: true,
                    ..
                },
                _,
            ) => self.component_same(scope, n, false, protected),
            (
                E::TypedOptions {
                    name,
                    method,
                    keywords,
                    ..
                },
                _,
            ) if super::graph_walk::builtin(name) => {
                if super::graph_walk::handles(
                    name,
                    *method,
                    n.args.len().saturating_sub(keywords.len()),
                ) {
                    self.graph_walk(scope, n, name, false, &[], protected)
                } else {
                    self.graph_analysis(scope, n, name, false, protected)
                }
            }
            (E::KeywordCall { name, method, .. }, _)
                if super::dispatch_strings::handles(name, *method) =>
            {
                self.string_slice(scope, n, name, false, protected)
            }
            (
                E::KeywordCall {
                    name: name @ ("in_mset" | "in_mmap"),
                    method: false,
                    ..
                },
                _,
            ) => Err(Diagnostic::new(format!(
                "{name} の型引数と引数を確認してください"
            ))),
            (
                E::KeywordCall {
                    name,
                    method: false,
                    ..
                }
                | E::TypedOptions {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if super::graph_reader::reader(name) => self.graph_reader(scope, n, hint, protected),
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::graph_reroot::handles(scope, n) =>
            {
                self.graph_reroot(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::graph_conversion::handles(scope, n) =>
            {
                self.graph_conversion(scope, n, hint, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::graph_functional::handles(scope, n) =>
            {
                self.graph_functional(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::graph_tree::handles(scope, n) =>
            {
                self.graph_tree(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::graph_hld::handles(scope, n) =>
            {
                self.graph_hld(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::math_call::handles(scope, n) =>
            {
                self.math_call(scope, n, hint, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::grid_rect::handles(scope, n) =>
            {
                self.grid_rect(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::math_extra::handles(scope, n) =>
            {
                self.math_extra(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::range_tables::handles(scope, n) =>
            {
                self.range_tables(scope, n, hint, protected)
            }
            (E::KeywordCall { .. }, _) if super::math_geometry::handles(scope, n) => {
                self.math_geometry(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::math_fold::handles(scope, n) =>
            {
                self.math_fold(scope, n, hint, protected)
            }
            (E::KeywordCall { .. }, _) if super::graph_queries::handles(scope, n) => {
                self.graph_query(scope, n, protected)
            }
            (E::KeywordCall { .. } | E::TypedOptions { .. }, _)
                if super::dispatch_graph::handles(scope, n) =>
            {
                self.dispatch_graph(scope, n, hint, protected)
            }
            (E::KeywordCall { .. }, _) if super::dispatch_views::handles(scope, n) => {
                self.dispatch_views(scope, n, protected)
            }
            (E::KeywordCall { .. }, _) if super::dispatch_sequence::handles(scope, n) => {
                self.dispatch_sequence(scope, n, hint, protected)
            }
            (E::KeywordCall { .. }, _) if super::dispatch_rank::handles(scope, n) => {
                self.dispatch_rank(scope, n, protected)
            }
            (E::KeywordCall { .. }, _) if super::dispatch_predicate::handles(scope, n) => {
                self.dispatch_predicate(scope, n, protected)
            }
            (E::KeywordCall { .. }, _) if super::dispatch_rectangles::handles(scope, n) => {
                self.dispatch_rectangles(scope, n, protected)
            }
            (
                E::Call {
                    name: "input",
                    method: false,
                    types,
                }
                | E::TypedOptions {
                    name: "input",
                    method: false,
                    types,
                    ..
                },
                _,
            ) if matches!(types.as_slice(), [t] if t.starts_with("set<")) => {
                self.set_input(scope, n, types[0], protected)
            }
            (E::Literal { ty, raw }, []) => match *ty {
                "i64" => Value::integer_literal(raw, false),
                "f64" => Value::float_literal(raw),
                "bool" if matches!(*raw, "true" | "false") => {
                    Ok(Value::new(*raw, Type::named("bool")))
                }
                "char" | "string" => literal::quoted(raw, *ty == "char"),
                other => Err(unsupported(other)),
            },
            (
                E::RangeSum {
                    edges,
                    method,
                    kwargs,
                },
                _,
            ) => self.range_sum_edges(scope, n, edges, *method, *kwargs, protected),
            (E::Name(name), []) => {
                scope.record_use(name, n.site);
                if let Some(symbol) = scope.find(name)
                    && symbol.ty.name == "function"
                {
                    return Ok(Value::new(&symbol.code, symbol.ty.clone()));
                }
                if scope.find(name).is_none()
                    && let Some(value) = super::utility::grid_constant(name)
                {
                    return Ok(value);
                }
                Value::name(scope, name)
            }
            (E::Lambda { .. } | E::TypedLambda { .. }, [_])
            | (E::BlockLambda { .. }, [])
            | (E::PatternLambda { .. }, _) => {
                self.validate_arrow(scope, n)?;
                Ok(Value::new("", Type::named("function")))
            }
            (E::Native(annotation), _) => self.native(scope, n, *annotation, protected),
            (E::Standard(name), _) if super::standard::search_iterator(name) => {
                self.iterator(scope, n, name, protected)
            }
            (E::ScalarUpdate { .. }, [_]) => self.scalar_update(scope, n, protected, false),
            (E::Unary("*"), [_]) => self.iterator(scope, n, "*", protected),
            (E::Binary("==" | "!=" | "<" | "<=" | ">" | ">=" | "+" | "-"), [_, _]) => {
                self.iterator_binary(scope, n, protected, false)
            }
            (E::StandardInit { ty, braced }, _) => {
                self.standard_init(scope, n, ty, *braced, protected)
            }
            (E::Standard(name), _) => self.qualified(scope, n, name, None, protected),
            (E::StandardTemplate { name, types }, _) => {
                self.qualified(scope, n, name, Some(types), protected)
            }
            (E::Unary(op), [child]) => {
                if *op == "-"
                    && let E::Literal { ty: "i64", raw } = child.kind
                {
                    return Value::integer_literal(raw, true).map_err(|e| e.at(child.site));
                }
                let value = self.expr(scope, child, None, protected)?;
                unary::apply_scoped(scope, op, value)
            }
            (E::Binary(op), [left, right]) => {
                let a = self.expr(scope, left, None, protected)?;
                let column =
                    (*op == "*" && a.ty.name == "matrix" && matches!(right.kind, E::Array))
                        .then(|| Type::new("vec", a.ty.args.clone()));
                let b = self.expr(scope, right, column.as_ref(), protected)?;
                if matches!(*op, "*" | "+" | "-") && a.ty.name == "matrix" && b.ty.name == "matrix"
                {
                    return super::dispatch_library::matrix_binary(scope, op, a, b);
                }
                if matches!(*op, "*" | "/") && (a.ty.name == "matrix" || b.ty.name == "matrix") {
                    return super::matrix_ops::binary(scope, op, a, b);
                }
                if *op == ".." {
                    return range::integer_range(scope, op, &[a, b]);
                }
                if (a.ty.is_modint() || b.ty.is_modint()) && !matches!(*op, "&&" | "||" | "**") {
                    return super::modint::binary(scope, op, a, b);
                }
                Value::binary_operand(scope, op, a, b, left.is_print_call())
            }
            (E::Slice(_), _) => self.slice(scope, n, protected),
            (E::Index, [owner, subscript]) => Ok(self
                .subscript(
                    scope,
                    owner,
                    subscript,
                    protected,
                    n.site,
                    super::reference::Projection::Read,
                )?
                .value),
            (E::Member(name), [owner]) => self.member_at(scope, owner, name, protected, n.site),
            (E::Conditional, [test, yes, no]) => {
                let cond = self.expr(scope, test, None, protected)?;
                infer::condition(&cond.ty)?;
                let yes = self.expr_with_copy(scope, yes, hint, copy_type, protected)?;
                let no = self.expr_with_copy(scope, no, hint, copy_type, protected)?;
                let target = copy_type
                    .filter(|ty| **ty == yes.ty && yes.ty == no.ty)
                    .or(hint);
                Value::conditional(cond, yes, no, target)
            }
            (E::Comprehension { .. }, _) => self.comprehension(scope, n, hint, protected),
            (
                E::KeywordCall {
                    name: "windows", ..
                },
                _,
            ) => self.windows(scope, n, None, protected),
            (
                E::KeywordCall {
                    name: "merge_intervals" | "min_k_span" | "try_min_k_span",
                    method: false,
                    ..
                },
                _,
            ) => self.span_or_intervals(scope, n, protected),
            (E::KeywordCall { name, method, .. }, _)
                if super::comprehension::handles(name)
                    && (*method || scope.find(name).is_none()) =>
            {
                self.sequence_algorithm(scope, n, protected)
            }
            (E::ArraySpread, _) => self.array_spread(scope, n, hint, protected),
            (E::DictSpread, _) => self.dict_spread(scope, n, hint, protected),
            (E::Tuple | E::Array, _) => {
                let array = matches!(n.kind, E::Array);
                let expected = hint.filter(|t| {
                    if array {
                        matches!(t.name.as_str(), "vec" | "array")
                    } else {
                        t.name == "tuple"
                    }
                });
                if let Some(t) = expected {
                    if array
                        && t.name == "array"
                        && t.args
                            .get(1)
                            .is_none_or(|dim| dim.name != args.len().to_string())
                    {
                        return Err(Diagnostic::new(
                            "配列リテラルの要素数を固定長配列の長さに揃えてください",
                        ));
                    }
                    if !array && t.args.len() != args.len() {
                        return Err(Diagnostic::new("タプルの要素数が代入先と一致しません"));
                    }
                }
                let values = args
                    .iter()
                    .enumerate()
                    .map(|(i, arg)| {
                        let elem = expected.and_then(|t| t.args.get(if array { 0 } else { i }));
                        if array && expected.is_some_and(|t| t.name == "vec") {
                            self.vector_element(scope, arg, elem, protected)
                        } else {
                            self.expr(scope, arg, elem, protected)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                if array {
                    Value::array(scope, values, expected)
                } else {
                    Value::tuple(scope, values, expected)
                }
            }
            (
                E::Call {
                    name,
                    method,
                    types,
                },
                _,
            ) => {
                if *method
                    && let Some(base) = args.first()
                    && (matches!(*name, "x" | "y" | "z" | "rot90_right" | "rot90_left")
                        || matches!(*name, "size" | "at" | "empty")
                            && super::coordinates::point_receiver(scope, base))
                {
                    return self.point_method(scope, n, name, protected);
                }
                if !*method
                    && *name == "make_point"
                    && scope.find(name).is_none()
                    && !self.records.contains(name)
                {
                    return self.make_point(scope, n, protected);
                }
                if *method && *name == "what" {
                    return self.exception_what(scope, args, !types.is_empty(), protected);
                }
                let name = *name;
                if !*method
                    && matches!(name, "min_k_span" | "try_min_k_span" | "merge_intervals")
                    && scope.find(name).is_none()
                {
                    return self.span_or_intervals(scope, n, protected);
                }
                if super::comprehension::handles(name) && (*method || scope.find(name).is_none()) {
                    return self.sequence_algorithm(scope, n, protected);
                }
                // A value binding with the same spelling is visible to navigation,
                // but does not hide a constructor. Built-in graph() is checked first.
                if !*method && self.records.contains(name) {
                    scope.record_use(name, n.site);
                    if name == "graph" {
                        return self.graph(scope, n, hint, protected);
                    }
                    return self.construct_record(scope, n, name, false, protected);
                }
                if !*method && matches!(name, "Point" | "Point2" | "Point3") && !types.is_empty() {
                    let ty = parse_type(&format!("{name}<{}>", types.join(",")))?;
                    return self.point(scope, args, ty, protected);
                }
                if super::matrix::handles(scope, n) {
                    return self.matrix(scope, n, hint, protected);
                }
                if super::graph_functional::handles(scope, n) {
                    return self.graph_functional(scope, n, protected);
                }
                if !*method && let Some(symbol) = scope.find(name) {
                    let callable = symbol.ty.name == "function";
                    let closure = self.closures.get(&symbol.code);
                    let alias = self.closures.named.get(&symbol.code).copied();
                    scope.record_use(name, n.site);
                    if !callable {
                        if matches!(
                            name,
                            "split" | "sample" | "shuffle" | "random_engine" | "recur" | "memoize"
                        ) || super::delta_ops::handles(scope, n)
                            || super::math_call::handles(scope, n)
                            || super::math_fold::handles(scope, n)
                            || super::math_extra::handles(scope, n)
                            || super::math_geometry::handles(scope, n)
                            || super::grid_rect::handles(scope, n)
                            || super::dispatch_matrix::operator(name)
                            || super::graph_analysis::handles(name)
                            || super::graph_walk::handles(name, false, n.args.len())
                        {
                            return Err(Diagnostic::new(format!(
                                "{name} は関数として呼び出せません"
                            )));
                        }
                        if !types.is_empty()
                            && matches!(
                                name,
                                "list"
                                    | "multiset"
                                    | "multimap"
                                    | "unordered_map"
                                    | "unordered_multimap"
                            )
                        {
                            return Err(Diagnostic::new("この呼び出しの明示型引数は未対応です"));
                        }
                        if matches!(
                            name,
                            "minmax"
                                | "trace"
                                | "irange"
                                | "list"
                                | "deque"
                                | "multiset"
                                | "multimap"
                                | "unordered_map"
                                | "unordered_multimap"
                                | "array"
                                | "queue"
                                | "stack"
                                | "min_heap"
                                | "max_heap"
                                | "transpose"
                                | "rotate90"
                                | "rotate90_left"
                                | "rotate180"
                                | "diagonal"
                                | "anti_diagonal"
                        ) {
                            return Err(Diagnostic::new(format!(
                                "{name} は関数として呼び出せません"
                            )));
                        }
                        return Err(Diagnostic::new(format!(
                            "現在は未対応の関数・メソッドです: {name}"
                        ))
                        .with_code("KUMA_API"));
                    }
                    // A split type parameter belongs to the builtin. When a
                    // function shadows it, Python invokes the local signature.
                    if !types.is_empty() && name != "split" {
                        return Err(Diagnostic::new(
                            "通常の関数とアロー関数には位置引数だけを渡してください",
                        ));
                    }
                    if let Some(closure) = closure {
                        return self.invoke_closure(scope, n.site, args, closure, protected);
                    }
                    let name = alias.unwrap_or(name);
                    let sig = self
                        .functions
                        .get(name)
                        .ok_or_else(|| unsupported(name))?
                        .signature
                        .clone();
                    let values = call::arguments(
                        scope,
                        &sig,
                        args.len(),
                        n.site,
                        protected,
                        |scope, i, expected, guarded| {
                            let arg = &args[i];
                            Ok(call::Argument {
                                value: self.expr(scope, arg, Some(expected), guarded)?,
                                location: arg.site,
                                is_name: matches!(arg.kind, E::Name(_)),
                            })
                        },
                    )?;
                    self.resolve(scope, name)?;
                    return call::emit(scope, &self.functions[name].signature, values, n.site);
                }
                if !*method && output::alias_name(name) && !types.is_empty() {
                    return Err(Diagnostic::new(format!(
                        "{name} には位置引数を指定してください"
                    )));
                }
                if !*method && matches!(name, "rd_line" | "rd_line_raw" | "GETLINE") {
                    return self.read_line_alias(scope, n, name, protected);
                }
                if super::delta_ops::handles(scope, n) {
                    return self.delta_ops(scope, n, protected);
                }
                if super::random_ops::handles(scope, n) {
                    return self.random_ops(scope, n, protected);
                }
                if !*method && super::pair_counts::handles(name) {
                    return self.pair_counts(scope, n, protected);
                }
                if super::interval_ops::handles(scope, n) {
                    return self.interval_ops(scope, n, hint, protected);
                }
                if super::list_transfer::handles(scope, n) {
                    return self.list_transfer(scope, n, protected);
                }
                if super::matrix_ops::handles(scope, n) {
                    return self.matrix_ops(scope, n, protected);
                }
                if super::distinct::handles(name, *method) {
                    return self.distinct(scope, n, name, hint, protected);
                }
                if super::removal::handles(name, *method) {
                    return self.removal(scope, n, name, hint, protected);
                }
                if matches!(name, "zip" | "zip_view")
                    || !*method && matches!(name, "zip_strict" | "zip_longest" | "product")
                {
                    return self.zip(scope, n, hint, protected);
                }
                if !*method && super::adaptors::handles(name) {
                    return self.adaptor(scope, n, hint, protected);
                }
                if !*method && matches!(name, "set" | "multiset") {
                    return self.ordered_set(scope, n, hint, protected);
                }
                if !*method && matches!(name, "list" | "deque") {
                    return self.linear(scope, n, hint, protected);
                }
                if !*method && matches!(name, "array" | "in_array") {
                    return self.array_constructor(scope, n, hint, protected);
                }
                // Rectangle callbacks use the snapshot receiver and a nested predicate.
                if super::predicate_index::handles(name)
                    && !super::dispatch_rectangles::handles(scope, n)
                {
                    return self.predicate_index(scope, n, name, protected);
                }
                if matches!(name, "partition_vec" | "sum_by_key") {
                    return self.group_values(scope, n, protected);
                }
                if matches!(name, "count_by" | "group_by" | "sum_by") {
                    return self.projected_sum_or_group(scope, n, protected);
                }
                if !*method && name == "optional" {
                    return self.optional(scope, n, hint, protected);
                }
                if super::math_call::handles(scope, n) {
                    return self.math_call(scope, n, hint, protected);
                }
                if super::grid_rect::handles(scope, n) {
                    return self.grid_rect(scope, n, protected);
                }
                if super::math_extra::handles(scope, n) {
                    return self.math_extra_with_hint(scope, n, hint, protected);
                }
                if super::range_tables::handles(scope, n) {
                    return self.range_tables(scope, n, hint, protected);
                }
                if super::math_geometry::handles(scope, n) {
                    return self.math_geometry(scope, n, protected);
                }
                if super::math_fold::handles(scope, n) {
                    return self.math_fold(scope, n, hint, protected);
                }
                if !*method && name == "segment_tree" {
                    if args.len() < 3 {
                        return self.additive_tree(scope, n, types, hint, protected);
                    }
                    return self.named_segment_tree(scope, n, types, hint, protected);
                }
                if super::local_templates::handles(name, *method) {
                    return self.local_template(scope, n, hint, protected);
                }
                if super::dispatch_rectangles::handles(scope, n) {
                    return self.dispatch_rectangles(scope, n, protected);
                }
                if matches!(
                    name,
                    "split" | "split_into" | "getline_vec" | "getline_into"
                ) {
                    return self.split_text(scope, n, protected);
                }
                // The numeric step adapter also recognizes reduce. Let the
                // aggregate checker bind its window fields and tuple patterns.
                if (name != "reduce" || !types.is_empty())
                    && super::dispatch_steps::handles(scope, n)
                {
                    return self.dispatch_steps(scope, n, protected);
                }
                if super::dispatch_predicate::handles(scope, n) {
                    return self.dispatch_predicate(scope, n, protected);
                }
                if super::dispatch_rank::handles(scope, n) {
                    return self.dispatch_rank(scope, n, protected);
                }
                if super::dispatch_strings::handles(name, *method)
                    && (*method || !self.records.contains(name))
                {
                    return self.string_slice(scope, n, name, types.is_empty(), protected);
                }
                if super::sequence_dp::handles(scope, n) {
                    return self.sequence_dp(scope, n, hint, protected);
                }
                if super::dispatch_library::handles(scope, n) {
                    return self.dispatch_library(scope, n, hint, protected);
                }
                if super::dispatch_sequence::handles(scope, n) {
                    return self.dispatch_sequence(scope, n, hint, protected);
                }
                if super::dispatch_views::handles(scope, n) {
                    return self.dispatch_views(scope, n, protected);
                }
                if super::graph_reroot::handles(scope, n) {
                    return self.graph_reroot(scope, n, protected);
                }
                if super::graph_conversion::handles(scope, n) {
                    return self.graph_conversion(scope, n, hint, protected);
                }
                if super::graph_tree::handles(scope, n) {
                    return self.graph_tree(scope, n, protected);
                }
                if super::graph_hld::handles(scope, n) {
                    return self.graph_hld(scope, n, protected);
                }
                if super::graph_queries::handles(scope, n) {
                    return self.graph_query(scope, n, protected);
                }
                if super::dispatch_graph::handles(scope, n) {
                    return self.dispatch_graph(scope, n, hint, protected);
                }
                if super::extra_acl::handles(scope, n, hint) {
                    return self.extra_acl(scope, n, hint, protected);
                }
                if *method
                    && matches!(name, "get" | "set" | "prod")
                    && args
                        .first()
                        .and_then(|a| super::extra_acl::family(scope, a))
                        .is_some_and(|s| matches!(s, "segment_tree" | "make_sum_segtree"))
                {
                    return self.segment_access(scope, n, protected);
                }
                if super::acl_container::handles(scope, n) {
                    return self.acl_container(scope, n, hint, protected);
                }
                if name == "sliced" {
                    return self.sliced(scope, n, hint, protected);
                }
                if name == "windows" {
                    return self.windows(scope, n, None, protected);
                }
                if matches!(name, "chmin" | "chmax") && types.is_empty() {
                    return self.window_extremum(scope, n, name, protected);
                }
                if matches!(name, "sum_all" | "to_vec") && types.is_empty() {
                    return self.row_method(scope, n, name, protected);
                }
                if (!*method && matches!(name, "iter_idx" | "idx_iter"))
                    || (*method
                        && matches!(
                            name,
                            "begin"
                                | "end"
                                | "cbegin"
                                | "cend"
                                | "rbegin"
                                | "rend"
                                | "crbegin"
                                | "crend"
                                | "base"
                        ))
                {
                    return self.iterator(scope, n, name, protected);
                }
                // A range-assignment tree has no additive update. Leave
                // add to the ordinary invalid-method diagnostic below,
                // including the normal argument checks before that error.
                let invalid_update = *method
                    && name == "add"
                    && args
                        .first()
                        .and_then(|source| super::extra_acl::family(scope, source))
                        .is_some_and(|kind| kind.starts_with("range_assign_"));
                if !*method && name == "aho_corasick"
                    || *method
                        && !invalid_update
                        && matches!(
                            name,
                            "add"
                                | "build"
                                | "pattern_count"
                                | "step"
                                | "failure_link"
                                | "output_link"
                                | "terminal_ids"
                                | "output_count"
                                | "match_counts"
                        )
                {
                    return self.automaton(scope, n, protected);
                }
                if !*method && matches!(name, "unordered_set" | "unordered_multiset") {
                    return self.hash_set(scope, n, hint, protected);
                }
                if !*method && name == "set_is_subset" {
                    return self.subset(scope, n, hint, protected);
                }
                if super::utility::handles(name) {
                    return self.utility(scope, n, protected);
                }
                if !*method && name == "graph_from_edges" {
                    return self.graph_from_edges(scope, n, hint, protected);
                }
                if super::graph_paths::handles(name) {
                    return self.path_alias(scope, n, name, protected);
                }
                if !*method && super::graph_reader::reader(name) {
                    return self.graph_reader(scope, n, hint, protected);
                }
                if !*method && matches!(name, "read_tree" | "read_graph") {
                    return self.read_adjacency(scope, n, name, protected);
                }
                if *method && name == "same" {
                    return self.component_same(scope, n, types.is_empty(), protected);
                }
                if super::graph::handles(name) {
                    return self.graph(scope, n, hint, protected);
                }
                if !*method && name == "accumulate" {
                    return self.standard(scope, n, name, protected);
                }
                if (!*method
                    && (matches!(
                        name,
                        "modint"
                            | "mint998244353"
                            | "mint1000000007"
                            | "dynamic_modint"
                            | "set_mod"
                            | "mint_mod"
                            | "mint_raw"
                            | "mint_cast"
                            | "mul_mod"
                    ) || matches!((name, args.len()), ("inv_mod", 1) | ("pow_mod", 2))))
                    || (*method && matches!(name, "val" | "mod" | "inv" | "pow"))
                {
                    return self.modint(scope, n, name, types, hint, protected);
                }
                if (!*method
                    && matches!(
                        name,
                        "pow_mod"
                            | "inv_mod"
                            | "floor_sum"
                            | "crt"
                            | "convolution998"
                            | "convolution_ll"
                            | "z_algorithm"
                            | "suffix_array"
                            | "lcp_array"
                    ))
                    || matches!(
                        name,
                        "z_algorithm_bytes" | "suffix_array_bytes" | "lcp_array_bytes"
                    )
                {
                    return self.acl(scope, n, name, hint, protected);
                }
                if types.is_empty() && matches!(name, "all" | "any" | "some" | "every") {
                    // Keep the original node for name lookup and receiver probes.
                    let aggregate = match name {
                        "some" => "any",
                        "every" => "all",
                        _ => name,
                    };
                    return self.aggregate(scope, n, aggregate, protected);
                }
                if (!*method && name == "prefix_sum3d") || (name == "range_sum" && args.len() == 7)
                {
                    return self.prefix3d(scope, n, name, !types.is_empty(), protected);
                }
                if matches!(name, "prefix_sum" | "range_sum")
                    || (!*method && matches!(name, "prefix_sum2d" | "prefix2d"))
                {
                    return self.prefix_lower(scope, n, name, protected);
                }
                if *method && matches!(name, "has_value" | "value_or" | "value") {
                    return self.optional_member(scope, n, name, protected);
                }
                if matches!(name, "frequencies" | "positions")
                    || (!*method && (name == "dict" || name == "map" && !types.is_empty()))
                    || (*method
                        && matches!(
                            name,
                            "keys"
                                | "values"
                                | "at"
                                | "get"
                                | "erase"
                                | "insert"
                                | "try_emplace"
                                | "insert_or_assign"
                        ))
                {
                    return self.dictionary(scope, n, name, types, hint, protected);
                }
                if self.options.optimize
                    && matches!(name, "sum" | "len" | "size")
                    && types.is_empty()
                    && args.len() == 1
                    && let Some(value) = self.slice_reduction(scope, n, protected)?
                {
                    return Ok(value);
                }
                if self.options.optimize
                    && name == "sum"
                    && types.is_empty()
                    && let [root] = args
                {
                    let fused = if matches!(root.kind, E::Comprehension { .. }) {
                        self.comprehension_sum(scope, root, protected)?
                    } else {
                        self.map_sum(scope, n, protected)?
                    };
                    if let Some(value) = fused {
                        return Ok(value);
                    }
                }
                if types.is_empty() && matches!(name, "enumerate" | "enumerate_view") {
                    return self.enumerate(scope, n, protected);
                }
                if types.is_empty() && name == "reduce" {
                    return self.reduce(scope, n, protected);
                }
                if types.is_empty() && name == "filter" {
                    return self.filter(scope, n, protected);
                }
                if types.is_empty() && name == "map" {
                    return self.map(scope, n, protected);
                }
                if !*method && name == "pair" {
                    return self.pair(scope, args, types, hint, protected);
                }
                if !*method && name == "desc" && types.is_empty() {
                    return self.vec_method(scope, n, name, protected);
                }
                if !*method && name == "vec" {
                    return self.vector(scope, args, types, hint, protected);
                }
                if types.is_empty()
                    && ((*method
                        && matches!(
                            name,
                            "sort_by"
                                | "push_back"
                                | "push_front"
                                | "append"
                                | "add_assign"
                                | "sub_assign"
                                | "pop_back"
                                | "clear"
                                | "empty"
                                | "reserve"
                                | "capacity"
                                | "max_size"
                                | "shrink_to_fit"
                                | "resize"
                                | "assign"
                        ))
                        || matches!(
                            name,
                            "sort"
                                | "stable_sort"
                                | "sorted"
                                | "sorted_by"
                                | "reverse"
                                | "reversed"
                                | "contains"
                        ))
                {
                    return self.vec_method(scope, n, name, protected);
                }
                if types.is_empty()
                    && matches!(
                        name,
                        "find" | "rfind" | "find_last_idx" | "find_idx" | "rfind_idx" | "count"
                    )
                {
                    return self.search(scope, n, name, protected);
                }
                if !types.is_empty() && name != "input" {
                    return Err(unsupported(name));
                }
                if !*method && matches!(name, "popv" | "popb") && args.len() != 1 {
                    return Err(Diagnostic::new(format!(
                        "{name}(変更可能なコンテナ) と書いてください"
                    )));
                }
                if !*method && name == "minmax" && args.len() != 2 {
                    return Err(Diagnostic::new(
                        "minmax(a, b) には位置引数を2つ指定してください",
                    ));
                }
                let types = types
                    .iter()
                    .map(|s| {
                        if *method {
                            parse_type(s)
                        } else {
                            crate::annotation::parse_type_with_records(s, self.records.names())
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                if name == "input" && !*method {
                    use super::reads::ReadType;
                    let base = input::base_type(&types, args.len(), hint, |record| {
                        Ok(matches!(
                            self.read_type(scope, record)?,
                            ReadType::Fixed | ReadType::Stock
                        ))
                    })?;
                    let dims = args
                        .iter()
                        .map(|arg| self.expr(scope, arg, None, protected))
                        .collect::<Result<Vec<_>>>()?;
                    let value =
                        input::input_with_base(scope, self.options.filename, n.site, base, &dims)?;
                    scope.effects.input(&types, &dims, &value.ty);
                    return Ok(value);
                }
                let mut values = Vec::with_capacity(args.len());
                for (i, arg) in args.iter().enumerate() {
                    let value = if i == 0 && *method && matches!(name, "push" | "pop") {
                        // Queue and heap probes precede both fallbacks.
                        // pop also tests the SortedList receiver.
                        let probes = if name == "pop" { 3 } else { 2 };
                        self.receiver_with_probes(scope, n, arg, protected, probes)
                    } else if i == 0 && *method {
                        self.receiver(scope, n, arg, protected)
                    } else {
                        self.expr(scope, arg, None, protected)
                    }?;
                    if i == 0
                        && value.ty.name == "bitset"
                        && let Some((method, _)) = super::bitset::method(n)
                    {
                        return self.fixed_bitset_method(scope, n, method, value, protected);
                    }
                    if i == 0
                        && (value.ty.name == "list"
                            && (*method && matches!(name, "front" | "back" | "pop_front")
                                || matches!(name, "popv" | "popb"))
                            || name == "popb" && matches!(value.ty.name.as_str(), "vec" | "string")
                            || matches!(name, "popv" | "popb") && value.ty.name == "deque")
                    {
                        return self.list_end(scope, n, &value, protected);
                    }
                    if i == 0
                        && *method
                        && name == "size"
                        && value.ty.name == "coordinate_compressor"
                    {
                        return self.compressor_member(scope, n, value, protected);
                    }
                    if i == 0 && *method && super::adaptors::handles(&value.ty.name) {
                        return self.adaptor_method(scope, n, &value, protected);
                    }
                    if i == 0
                        && *method
                        && name == "size"
                        && matches!(value.ty.name.as_str(), "list" | "deque")
                    {
                        return super::linear::query(scope, n, &value);
                    }
                    values.push(value);
                }
                match name {
                    _ if !*method && output::alias_name(name) => {
                        output::output_alias(scope, name, &values)
                    }
                    "discard_line" if !*method && values.is_empty() => {
                        Ok(Value::new("kuma_rt::discard_line()", Type::named("void")))
                    }
                    "fast_io" if !*method => {
                        if !values.is_empty() {
                            return Err(Diagnostic::new("fast_io は引数を取りません"));
                        }
                        crate::value::ordered(scope, &values, Type::named("bool"), |_| {
                            "(::fast_io)()".to_owned()
                        })
                    }
                    "print" | "debug" if !*method => {
                        let debug = name == "debug";
                        let values = values
                            .into_iter()
                            .zip(args)
                            .map(|(v, arg)| {
                                output::summary(scope, v, debug).map_err(|e| e.at(arg.site))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        if !debug
                            && let [view] = values.as_slice()
                            && view.ty.name == "windows_view"
                        {
                            let row = Type::new("window_row", view.ty.args.clone());
                            if let Some(element) = output::numeric_window(&row) {
                                let code = output::print_windows(scope, view, element, &[])?;
                                scope.effects.print(&[Value::new("", row)]);
                                return Ok(code);
                            }
                        }
                        let value = output::write(
                            scope,
                            &values,
                            self.options.optimize,
                            args.iter().all(Expr::pure),
                            debug,
                        )?;
                        scope.effects.uses_struct_format |=
                            values.iter().any(|v| self.records.describes(&v.ty, debug));
                        scope.effects.print(&values);
                        Ok(value)
                    }
                    "range" | "irange" if !*method => range::integer_range(scope, name, &values),
                    "size"
                        if *method
                            && values.first().is_some_and(|v| v.ty.name == "aho_corasick") =>
                    {
                        if values.len() != 1 {
                            return Err(super::automaton::invalid(name));
                        }
                        super::automaton::call(scope, name, &values)
                    }
                    "size"
                        if *method
                            && values.len() == 1
                            && matches!(
                                values[0].ty.name.as_str(),
                                "unordered_set" | "unordered_multiset" | "multiset"
                            ) =>
                    {
                        crate::value::ordered_with_borrow(
                            scope,
                            &values,
                            Type::named("i64"),
                            true,
                            |ns| {
                                format!(
                                    "([&]() {{ return static_cast<long long>({}.size()); }}())",
                                    ns[0]
                                )
                            },
                        )
                    }
                    "size" | "len" if values.len() == 1 && values[0].filtered.is_some() => {
                        let (original, predicate) = values[0].filtered.as_deref().unwrap();
                        let item = original.ty.args[0]
                            .cpp()
                            .ok_or_else(|| unsupported(&original.ty.name))?;
                        super::dictionary::ordered_keys(
                            scope,
                            std::slice::from_ref(original),
                            Type::named("i64"),
                            true,
                            |scope, names| {
                                let input = &names[0];
                                self.threshold_reduce(scope, &args[0], original, input, predicate)
                                    .unwrap_or_else(|| {
                                        format!(
                                            "kuma_rt::count_matching<{item}>({input}, {predicate})"
                                        )
                                    })
                            },
                        )
                    }
                    "size" | "len" if values.len() == 1 => {
                        // Preserve diagnostics and temporary numbering from checking the sort.
                        if let Some(owner) = self.unordered_input(scope, &args[0], &values[0]) {
                            self.facts.used_refinements = true;
                            builtin::reduction(scope, name, &[owner])
                        } else {
                            builtin::reduction(scope, name, &values)
                        }
                    }
                    "sum" | "size" | "len" => builtin::reduction(scope, name, &values),
                    "min" | "max" | "minmax" if !*method && values.len() == 2 => {
                        if name == "minmax" {
                            for (v, arg) in values.iter().zip(args) {
                                v.ty.owned(false).map_err(|e| e.at(arg.site))?;
                            }
                        }
                        let op = match name {
                            "min" => Extrema::Min,
                            "max" => Extrema::Max,
                            _ => Extrema::MinMax,
                        };
                        Value::extrema(scope, op, values.try_into().unwrap())
                    }
                    "i32" | "i64" | "i128" | "u32" | "u64" | "u128" | "ld" | "f64" | "double"
                    | "ll" | "longlong" | "int"
                        if !*method && values.len() == 1 =>
                    {
                        let (value, feature) =
                            builtin::numeric_cast(scope, name, values.into_iter().next().unwrap())?;
                        if let Some(feature) = feature {
                            scope.effects.add(match feature {
                                builtin::CastFeature::IntegralCast => "INTEGRAL_CAST",
                                builtin::CastFeature::StockUnsignedCast => "STOCK_UNSIGNED_CAST",
                            });
                        }
                        Ok(value)
                    }
                    // Reach this fallback only after checking every argument,
                    // so a nested unresolved call retains its own location.
                    _ if (!*method
                        && (self.unknown_free_call(scope, name)
                            || (matches!(name, "max" | "min") && values.len() != 1)))
                        || invalid_update
                        || (*method && super::api_diagnostic::unknown_method(name))
                        || (*method
                            && values.first().is_some_and(|owner| {
                                owner.ty.name.starts_with("record:")
                                    || (matches!(name, "push" | "pop") && owner.ty.name == "vec")
                                    || matches!(
                                        name,
                                        "replace_all" | "partition_text" | "count_substr"
                                    )
                            })) =>
                    {
                        for value in &values {
                            value.ty.owned(false)?;
                        }
                        Err(
                            Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                                .with_code("KUMA_API"),
                        )
                    }
                    _ => Err(unsupported(name)),
                }
            }
            (E::KeywordCall { name, method, .. }, _)
                if (*method && super::api_diagnostic::unknown_method(name))
                    || (!*method && self.unknown_free_call(scope, name)) =>
            {
                Err(Diagnostic::new(
                    "この組み込み関数は名前付き引数に対応していません",
                ))
            }
            (E::CompareChain(operators), _) => {
                // Without an initializer, stack<T> s can also be a comparison.
                // Only offer the declaration hint after name resolution fails.
                self.comparison_chain(scope, operators, args, protected).map_err(|err| {
                    if err.code == "KUMA_NAME"
                        && let [("<", open), (">", _)] = operators.as_slice()
                        && let [head, element, binding] = args
                        && err.location == Some(head.site)
                        && head.site.line == open.line
                        && head.site.end_column == open.column
                        && let E::Name(kind @ ("stack" | "queue")) = head.kind
                        && let E::Name(ty) = element.kind
                        && let E::Name(var) = binding.kind
                        && parse_type(&format!("{kind}<{ty}>")).is_ok()
                    {
                        return err.with_hint(format!(
                            "空のコンテナを宣言するには {kind}<{ty}> {var}{{}} のように初期化してください。"
                        ));
                    }
                    err
                })
            }
            (E::Unsupported(what), _) => Err(unsupported(what)),
            _ => Err(unsupported("expression shape")),
        }
    }
}
