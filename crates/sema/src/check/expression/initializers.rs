//! The declaration supplies a storage type. Keep constructor selection separate
//! from literal inference, which can run without any expected type.
use crate::{
    Diagnostic, Type,
    check::{self, Checker, Result},
    infer,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

fn tuple_arity(ty: &Type, count: usize) -> Result<()> {
    if ty.args.len() != count {
        return Err(Diagnostic::new("タプルの要素数が代入先と一致しません"));
    }
    Ok(())
}

impl Checker<'_> {
    // Aggregates construct their stored members, unlike empty dynamic
    // containers and disengaged optionals. Some checked providers (e.g.
    // scc_graph(0)) need arguments even to create an empty storage object.
    pub(in crate::check) fn check_stored_default(&self, ty: &Type) -> Result<()> {
        let mut pending = vec![ty];
        let mut seen = BTreeSet::new();
        while let Some(item) = pending.pop() {
            if let Some(name) = item.name.strip_prefix("record:") {
                if seen.insert(name) {
                    pending.extend(self.records.get(name)?.fields.iter().map(|f| &f.ty));
                }
                continue;
            }
            match item.name.as_str() {
                "pair" | "tuple" => pending.extend(&item.args),
                "array" if item.args[1].name != "0" => pending.push(&item.args[0]),
                "rolling_hash"
                | "k_smallest_sum"
                | "heavy_light"
                | "range_min_static"
                | "wavelet_matrix"
                | "weighted_wavelet_matrix"
                | "subset_sum_counter"
                | "sparse_table"
                | "sliding_window_aggregation"
                | "scc_graph"
                | "two_sat"
                | "max_flow"
                | "min_cost_flow"
                | "range_add_range_sum"
                | "range_add_range_min"
                | "range_add_range_max"
                | "range_assign_range_min"
                | "range_assign_range_sum"
                | "connected_components_result"
                | "strongly_connected_components_result"
                | "grid_bfs_result"
                | "shortest_path_result"
                | "bellman_ford_result"
                | "floyd_warshall_result" => {
                    return Err(Diagnostic::new(format!(
                        "{item} の要素には初期値が必要です"
                    )));
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(super) fn initializer(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let ty = hint.ok_or_else(|| unsupported("untyped initializer"))?;
        let E::DirectInit { braced } = n.kind else {
            if matches!(ty.name.as_str(), "pair" | "tuple" | "array")
                || ty.name.starts_with("record:")
            {
                self.check_stored_default(ty)?;
            }
            return self.typed_initializer(scope, n, ty, protected);
        };
        let args = n.args.as_slice();
        if args.is_empty() && ty.name != "void" {
            self.check_stored_default(ty)?;
            let cpp = ty.cpp().ok_or_else(|| unsupported("initializer type"))?;
            return Ok(Value::new(
                format!("std::type_identity_t<{cpp}>{{}}"),
                ty.clone(),
            ));
        }
        if let Some(value) = self.iterator_constructor(scope, n, ty, protected)? {
            return Ok(value);
        }
        match ty.name.as_str() {
            "string" if braced => self.string_list(scope, n, protected),
            "string" if args.len() > 1 => self.string_slice(scope, n, "string", true, protected),
            kind if check::map_entries::associative(kind) => {
                self.direct_associative(scope, n, ty, braced, protected)
            }
            "matrix" => self.direct_matrix(scope, n, ty, braced, protected),
            "union_find" | "weighted_union_find" | "fenwick" | "range_fenwick" => {
                self.acl_container(scope, n, hint, protected)
            }
            "comb" => self.math_call(scope, n, hint, protected),
            "graph" => self.construct_graph(scope, n, &[], hint, protected),
            "segment_tree" if args.len() < 3 => self.additive_tree(scope, n, &[], hint, protected),
            "segment_tree" => self.named_segment_tree(scope, n, &[], hint, protected),
            "array" => self.direct_array(scope, n, ty, braced, protected),
            kind if braced
                && (check::adaptors::handles(kind)
                    || matches!(kind, "deque" | "list" | "setpq")) =>
            {
                self.listed_sequence(scope, n, ty, protected)
            }
            "setpq" => self.storage(scope, n, hint, hint, protected),
            "deque" | "list" => self.linear(scope, n, hint, protected),
            "pair" | "tuple" if args.len() == 1 => {
                let arg = &args[0];
                let value = self.expr(scope, arg, hint, protected)?;
                value.ty.owned(false).map_err(|e| e.at(arg.site))?;
                value
                    .convert(ty, infer::Context::Implicit)
                    .map_err(|e| e.at(arg.site))
            }
            "pair" => self.pair(scope, args, &[], hint, protected),
            "tuple" => {
                tuple_arity(ty, args.len())?;
                let fields = args
                    .iter()
                    .zip(&ty.args)
                    .map(|(arg, t)| self.expr(scope, arg, Some(t), protected))
                    .collect::<Result<Vec<_>>>()?;
                Value::tuple(scope, fields, hint)
            }
            _ if ty.is_modint() => self.direct_modint(scope, args, ty, protected),
            _ => self.typed_initializer(scope, n, ty, protected),
        }
    }

    fn direct_modint(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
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
            return Err(
                Diagnostic::new(format!("{} の引数は整数にしてください", ty.name)).at(arg.site),
            );
        }
        let cpp = ty.cpp().ok_or_else(|| unsupported("modint type"))?;
        Ok(Value::new(format!("{cpp}({})", v.code), ty.clone()))
    }

    // Default initialization and direct construction share these providers.
    // Containers with runtime state must run their own setup before the scalar
    // and aggregate value-initialization fallback.
    fn typed_initializer(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let hint = Some(ty);
        let name = ty.name.as_str();
        if matches!(name, "multimap" | "unordered_map" | "unordered_multimap") {
            return self.map_entries(scope, n, hint, protected);
        }
        if matches!(n.kind, E::DefaultInit)
            && matches!(
                name,
                "array"
                    | "bitset"
                    | "deque"
                    | "list"
                    | "set"
                    | "multiset"
                    | "unordered_set"
                    | "unordered_multiset"
                    | "vec"
                    | "dict"
                    | "string"
                    | "coordinate_compressor"
                    | "random_engine"
                    | "functional_graph_info"
                    | "functional_graph_orbit"
                    | "functional_graph_doubling"
            )
        {
            return Ok(Value::new("{}", ty.clone()));
        }
        match name {
            "optional" => return self.optional(scope, n, hint, protected),
            "lazy_segment_tree" => return self.direct_lazy(scope, n, ty, protected),
            kind if check::adaptors::handles(kind) => {
                return self.adaptor(scope, n, hint, protected);
            }
            "imos" | "imos2d" if matches!(n.kind, E::DefaultInit) => {
                return self.dispatch_imos(scope, n, hint, protected);
            }
            "sparse_table" | "disjoint_sparse_table" | "sliding_window_aggregation" => {
                return self.range_tables(scope, n, hint, protected);
            }
            _ if check::extra_acl::handles(scope, n, hint) => {
                return self.extra_acl(scope, n, hint, protected);
            }
            "Point" => return self.point(scope, &n.args, ty.clone(), protected),
            _ => {}
        }
        let args = n.args.as_slice();
        if let E::DefaultInit = n.kind {
            return self.default_value(scope, n, ty, protected);
        } else if ty.name == "vec" {
            if matches!(n.kind, E::DirectInit { braced: true }) {
                return self.vector_list(scope, args, ty, protected);
            }
            return self.vector(scope, args, &[], Some(ty), protected);
        } else if let Some(record) = ty.name.strip_prefix("record:") {
            return self.construct_record(scope, n, record, true, protected);
        } else if ty.is_numeric() || matches!(ty.name.as_str(), "bool" | "char" | "string") {
            // Scalar conversion is applied once by the declaration. A
            // failed lookup must retain the operand's own source site.
            let [argument] = args else {
                return Err(Diagnostic::new(
                    "この型の直接初期化には値を1つ指定してください",
                ));
            };
            let value = self.expr(scope, argument, Some(ty), protected)?;
            let paren = matches!(n.kind, E::DirectInit { braced: false });
            // Only explicit direct initialization can request a numeric
            // conversion. Do not relax assignment or list narrowing.
            if name == "char" && value.ty.is_integer() && !paren {
                return Self::braced_character(value).map_err(|e| e.at(argument.site));
            }
            if name == "char" && value.ty.is_integer()
                || matches!(name, "i32" | "i64")
                    && (value.ty.name == "char"
                        || paren && matches!(value.ty.name.as_str(), "f64" | "ld"))
            {
                return Self::explicit_numeric(scope, name, value);
            }
            return Ok(value);
        }
        self.direct_constructor(scope, n, ty, protected)
    }

    // Some storage types have a checked factory but no special list syntax.
    // Resolve operands once so a copy can win before the size/sequence
    // overload. Do not resolve a constructor as a user function of that name.
    fn direct_constructor(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = ty.name.as_str();
        let mut args = Vec::new();
        for arg in &n.args {
            let target = match (&arg.kind, name) {
                (
                    E::Array,
                    "coordinate_compressor"
                    | "range_min_static"
                    | "wavelet_matrix"
                    | "weighted_wavelet_matrix",
                ) => Some(Type::new("vec", ty.args.clone())),
                (E::Array, "prefix2d") => {
                    Some(Type::new("vec", vec![Type::new("vec", ty.args.clone())]))
                }
                (E::Array, "rolling_hash") => Some(Type::new("vec", vec![Type::named("char")])),
                // Graph and range constructors already know how to supply
                // their own element type to an empty sequence literal.
                (E::Array, _) if arg.args.is_empty() => {
                    args.push(Expr {
                        site: arg.site,
                        kind: E::Array,
                        args: vec![],
                    });
                    continue;
                }
                _ => None,
            };
            let value = self.expr(scope, arg, target.as_ref(), protected)?;
            if n.args.len() == 1 && &value.ty == ty {
                value.ty.owned(false)?;
                return Ok(value);
            }
            args.push(check::reference::resolved(arg.site, value));
        }
        let constructor = name
            .strip_prefix("geo:")
            .filter(|&shape| shape != "Affine2")
            .and_then(check::geometry::shape)
            .map_or(name, |(api, _)| api);
        let call = Expr {
            site: n.site,
            kind: E::Call {
                name: constructor,
                method: false,
                types: vec![],
            },
            args,
        };
        let hint = Some(ty);
        match name {
            _ if constructor != name => self.math_geometry(scope, &call, protected),
            "bitset" => self.bitset_constructor(scope, &call, &[&ty.args[0].name], protected),
            "imos" | "imos2d" => self.dispatch_imos(scope, &call, hint, protected),
            "random_engine" => self.random_ops(scope, &call, protected),
            "aho_corasick" => self.automaton(scope, &call, protected),
            "heavy_light" => self.graph_hld(scope, &call, protected),
            "lowest_common_ancestor" | "functional_graph_info" => {
                self.dispatch_graph(scope, &call, hint, protected)
            }
            "functional_graph_orbit" | "functional_graph_doubling" => {
                self.graph_functional(scope, &call, protected)
            }
            "rolling_hash" => self.sequence_text(scope, &call, hint, protected),
            "prefix2d" => self.prefix_lower(scope, &call, name, protected),
            "coordinate_compressor" => self.compressor(scope, &call, hint, protected),
            "range_min_static" => self.range_tables(scope, &call, hint, protected),
            "k_smallest_sum" | "wavelet_matrix" | "weighted_wavelet_matrix" => {
                self.sequence_index(scope, &call, hint, protected)
            }
            "subset_sum_counter" | "dp_options" => self.sequence_dp(scope, &call, hint, protected),
            "range_add_range_sum"
            | "range_add_range_min"
            | "range_add_range_max"
            | "range_assign_range_min"
            | "range_assign_range_sum" => self.extra_acl(scope, &call, hint, protected),
            _ => Err(Diagnostic::new(format!(
                "{ty} の直接初期化には同じ型の値を1つ指定してください"
            ))),
        }
    }

    fn default_value(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if ty.name == "void" {
            return Err(Diagnostic::new("void は値初期化できません"));
        }
        match ty.name.as_str() {
            "aho_corasick" | "dp_options" => {
                // Aho-Corasick's default constructor is explicit.
                let cpp = ty.cpp().ok_or_else(|| unsupported("initializer type"))?;
                return Ok(Value::new(format!("{cpp}{{}}"), ty.clone()));
            }
            "matrix" => {
                return self.matrix_rows(scope, None, ty.args.first().cloned(), false, protected);
            }
            "graph" => return self.construct_graph(scope, n, &[], Some(ty), protected),
            "segment_tree" => {
                return self.additive_tree(scope, n, &[], Some(ty), protected);
            }
            _ => {}
        }
        // The checked annotation supplies the storage type. Special
        // constructors above must retain their own runtime setup.
        if ty.is_numeric()
            || ty.is_modint()
            || ty.name.starts_with("record:")
            || matches!(
                ty.name.as_str(),
                "bool"
                    | "char"
                    | "pair"
                    | "tuple"
                    | "dfs_result"
                    | "fenwick"
                    | "range_fenwick"
                    | "interval_set"
                    | "comb"
                    | "trie"
                    | "prefix2d"
                    | "setpq"
                    | "lowest_common_ancestor"
                    | "union_find"
                    | "weighted_union_find"
            )
        {
            return Ok(Value::new("{}", ty.clone()));
        }
        Err(Diagnostic::new(format!("{ty} には初期値が必要です")))
    }

    pub(super) fn collection_literal(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = n.args.as_slice();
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
            if !array {
                tuple_arity(t, args.len())?;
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
}
