//! Checked graph operations which need additional runtime headers.
use super::{Checker, HeaderFeature, Result, graph, utility::snapshot};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

#[path = "graph_negative.rs"]
mod negative;

const LCA: &str = "lowest_common_ancestor";
const FOREST: &str = "minimum_spanning_forest";
const INFO: &str = "functional_graph_info";
const BELLMAN: &str = "bellman_ford_result";
const FLOYD: &str = "floyd_warshall_result";

pub(super) fn receiver_kind<'a>(scope: &'a Scope, node: &'a Expr<'_>) -> Option<&'a str> {
    match &node.kind {
        E::Name(name) => Some(scope.find(name)?.ty.name.as_str()),
        E::Resolved(value) => Some(value.0.ty.name.as_str()),
        E::Call { name, .. } | E::KeywordCall { name, .. } if scope.find(name).is_none() => {
            Some(if filtered(name).is_some() {
                name.strip_suffix("_if").unwrap_or("graph")
            } else {
                name
            })
        }
        E::Index => {
            let E::Name(key) = node.args.first()?.kind else {
                return None;
            };
            let ty = &scope.find(key)?.ty;
            match ty.name.as_str() {
                "vec" | "array" | "deque" => Some(&ty.args.first()?.name),
                "dict" => Some(&ty.args.get(1)?.name),
                _ => None,
            }
        }
        _ => None,
    }
}

// Number of endpoint arguments before the predicate, and whether the
// underlying algorithm accepts an optional distance limit afterwards.
fn filtered(name: &str) -> Option<(usize, bool)> {
    Some(match name {
        "filtered_edges" | "dfs_forest_if" => (0, false),
        "floyd_warshall_if" => (0, true),
        "bfs_if" | "dfs_if" | "bfs_dist_if" | "dijkstra_dist_if" | "zero_one_bfs_dist_if" => {
            (1, false)
        }
        "dijkstra_if" | "zero_one_bfs_if" | "bellman_ford_if" => (1, true),
        "bfs_path_if" | "dijkstra_path_if" => (2, false),
        _ => return None,
    })
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = node.kind
    else {
        return false;
    };
    match name {
        _ if filtered(name).is_some() => method || scope.find(name).is_none(),
        "to_adjacency_matrix" => method,
        _ if method
            && negative::handles(
                name,
                node.args.first().and_then(|arg| receiver_kind(scope, arg)),
            ) =>
        {
            true
        }
        _ if super::graph_walk::handles(name, method, node.args.len()) => true,
        _ if super::graph_analysis::handles(name) => true,
        INFO => !method,
        "dfs" | "dfs_forest" | "kruskal" | "to_edge_list" | "write_graph" | "bellman_ford"
        | "floyd_warshall" | LCA => true,
        "size" | "depth" | "root_distance" | "query" | "kth_ancestor" | "distance_cost"
        | "distance_edges" => {
            method && node.args.first().and_then(|arg| receiver_kind(scope, arg)) == Some(LCA)
        }
        "is_spanning_tree" => {
            method
                && matches!(
                    node.args.first().and_then(|arg| receiver_kind(scope, arg)),
                    Some(FOREST | "kruskal")
                )
        }
        _ => false,
    }
}

fn vector(item: Type) -> Type {
    Type::new("vec", vec![item])
}

fn ordinary(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "i32" | "i64")
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn cost(ty: &Type) -> Type {
    ty.args
        .first()
        .cloned()
        .unwrap_or_else(|| Type::named("i64"))
}

pub(super) fn guarded(protected: &BTreeSet<String>, owner: &Value) -> BTreeSet<String> {
    let mut result = protected.clone();
    result.extend(owner.origins.iter().cloned());
    result
}

pub(super) fn has_fields(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        INFO | FOREST
            | "tree_info"
            | "tree_diameter_result"
            | "dfs_result"
            | "grid_bfs_result"
            | "functional_graph_doubling"
            | "functional_graph_orbit"
            | BELLMAN
            | FLOYD
            | LCA
            | "low_link_result"
            | "euler_trail_result"
            | "graph_cycle_result"
    )
}

pub(super) fn field(owner: Value, name: &str) -> Result<Value> {
    let kind = owner.ty.name.as_str();
    let ints = || vector(Type::named("i32"));
    let distances = || {
        vector(Type::new(
            "pair",
            vec![Type::named("bool"), cost(&owner.ty)],
        ))
    };
    let (method, ty) = match (kind, name) {
        ("low_link_result", "order" | "low" | "bridges" | "articulation_points")
        | ("euler_trail_result" | "graph_cycle_result", "vertices" | "edge_ids") => ("", ints()),
        ("euler_trail_result" | "graph_cycle_result", "found") => ("", Type::named("bool")),
        ("grid_bfs_result", "dist") => {
            let code = format!(
                "([&]() {{ const auto& result = {}; const auto& path = result.native(); std::vector<std::pair<bool,long long>> out; out.reserve(path.dist.size()); for (auto d : path.dist) if (d == path.inf) out.emplace_back(false, 0); else out.emplace_back(true, d); return out; }}())",
                owner.code
            );
            return Ok(Value::new(code, distances()));
        }
        ("grid_bfs_result", "parent" | "parent_edge") => (name, ints()),
        (BELLMAN, "dist") => ("distances", distances()),
        (FLOYD, "dist") => ("distances", vector(distances())),
        (BELLMAN, "parent") => ("parents", ints()),
        (BELLMAN, "parent_edge") => ("parent_edges", ints()),
        (BELLMAN, "negative") => ("negative_vertices", vector(Type::named("bool"))),
        (LCA, "depth") => ("depths", ints()),
        (LCA, "up") => ("up", vector(ints())),
        (LCA, "root_distance") => ("root_distances", vector(cost(&owner.ty))),
        (INFO, "cycle_id" | "distance_to_cycle" | "cycle_entry") | (FOREST, "edge_ids") => {
            ("", ints())
        }
        (INFO, "cycles") => ("", vector(ints())),
        ("tree_info", "parent" | "parent_edge" | "depth" | "order" | "subtree_size")
        | (
            "dfs_result",
            "root" | "component" | "entry_time" | "exit_time" | "preorder" | "postorder" | "roots"
            | "parent" | "parent_edge" | "depth",
        )
        | ("functional_graph_orbit", "route")
        | ("tree_diameter_result", "path") => ("", ints()),
        ("tree_diameter_result", "from" | "to")
        | ("functional_graph_orbit", "cycle_begin" | "cycle_length") => ("", Type::named("i32")),
        ("tree_diameter_result", "distance") => ("", cost(&owner.ty)),
        ("functional_graph_doubling", "jump_table") => ("jump_table", vector(ints())),
        ("dfs_result", _) => {
            return Err(Diagnostic::new(format!(
                "DFS結果のフィールドがありません: {name}"
            )));
        }
        (FOREST, "cost") => ("", cost(&owner.ty)),
        (FOREST, "components") => ("", Type::named("i32")),
        _ => {
            return Err(Diagnostic::new(format!(
                "{} のフィールドがありません: {name}",
                owner.ty
            )));
        }
    };
    let code = if matches!(kind, BELLMAN | FLOYD | LCA) && !owner.ty.args.is_empty() {
        negative::field(&owner, method, &ty)?
    } else if kind == "dfs_result" {
        format!("{}(({}).{name})", cpp(&ty)?, owner.code)
    } else if method.is_empty() {
        format!("static_cast<{}>(({}).{name})", cpp(&ty)?, owner.code)
    } else {
        format!("({}).{method}()", owner.code)
    };
    Ok(Value::new(code, ty))
}

// Adjacency list literals form a single initializer. Weighted empty lists
// choose pair<i64,i64> for the signed negative-path overload.
pub(super) fn weighted_empty(node: &Expr<'_>) -> bool {
    matches!(node.kind, E::Array)
        && node
            .args
            .iter()
            .all(|row| matches!(row.kind, E::Array) && row.args.is_empty())
}

fn edge_cost(entry: &Type) -> Option<&Type> {
    entry.args.get(1)
}

fn weight_arg(ty: &Type) -> Result<String> {
    if ordinary(ty) {
        Ok(String::new())
    } else {
        Ok(format!("<{}>", cpp(ty)?))
    }
}

impl Checker<'_> {
    pub(super) fn dispatch_graph(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        expected: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, types, kwargs) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice(), &[][..]),
            E::KeywordCall { name, keywords, .. } => (*name, &[][..], keywords.as_slice()),
            E::TypedOptions {
                name,
                types,
                keywords,
                ..
            } => {
                let (args, options) = node
                    .args
                    .split_at(node.args.len().saturating_sub(keywords.len()));
                return self.dispatch_edges(
                    scope,
                    name,
                    args,
                    types,
                    keywords.iter().copied().zip(options),
                    protected,
                );
            }
            _ => return Err(unsupported("graph operation")),
        };
        let args = node.args.as_slice();
        let plain = types.is_empty() && kwargs.is_empty();
        if let Some((count, optional)) = filtered(name) {
            let required = count + 2;
            if !plain || !(required..=required + usize::from(optional)).contains(&args.len()) {
                return Err(Diagnostic::new(format!(
                    "{name} のグラフ、始点、通行条件を確認してください"
                )));
            }
            return self.filtered_graph(scope, node, expected, protected, (name, count));
        }
        match name {
            "to_adjacency_matrix" => {
                if args.len() != 1 || !plain {
                    return Err(Diagnostic::new("G.to_adjacency_matrix() と書いてください"));
                }
                let g = self.expr(scope, &args[0], None, protected)?;
                if g.ty.name != "graph" {
                    return Err(
                        Diagnostic::new("to_adjacency_matrix は graph に使ってください")
                            .at(args[0].site),
                    );
                }
                let row = vector(Type::named("i64"));
                let rows = vector(row.clone());
                scope.effects.uses_graph_path = true;
                let code = format!(
                    "([](const auto& g) {{ {} matrix(g.n, {}(g.n)); for (const auto& edge : g.edges) {{ matrix[edge.from][edge.to] = 1; if (!g.directed) matrix[edge.to][edge.from] = 1; }} return matrix; }}(({}).native()))",
                    cpp(&rows)?,
                    cpp(&row)?,
                    g.code
                );
                Ok(Value::new(code, rows))
            }
            _ if super::graph_walk::handles(
                name,
                matches!(
                    node.kind,
                    E::Call { method: true, .. } | E::KeywordCall { method: true, .. }
                ),
                args.len(),
            ) =>
            {
                self.graph_walk(scope, node, name, types.is_empty(), kwargs, protected)
            }
            _ if super::graph_analysis::handles(name) => {
                self.graph_analysis(scope, node, name, plain, protected)
            }
            INFO => {
                if !plain || args.len() != 1 {
                    return Err(Diagnostic::new(format!(
                        "{name} の遷移列と整数引数を確認してください"
                    )));
                }
                let transitions = self.graph_sequence(scope, &args[0], protected)?;
                if !graph::integer_sources(&transitions.ty)
                    || matches!(transitions.ty.name.as_str(), "zip_view" | "product_view")
                {
                    return Err(Diagnostic::new(format!(
                        "{name} の遷移先は整数の列にしてください"
                    ))
                    .at(args[0].site));
                }
                scope
                    .effects
                    .header_features
                    .insert(HeaderFeature::FunctionalGraph);
                let kind = transitions.ty.name.clone();
                ordered_with_borrow(scope, &[transitions], Type::named(INFO), true, |ns| {
                    let source = &ns[0];
                    let items = match kind.as_str() {
                        "range" => format!("{source}, ::kuma_rt::sequence_length({source})"),
                        "SortedList" => format!("{source}.snapshot()"),
                        _ => source.clone(),
                    };
                    format!(
                        "::functional_graph_info(::ac_graph_detail::checked_functional_next({items}))"
                    )
                })
            }
            "dfs" | "dfs_forest" => {
                if !plain || args.len() != if name == "dfs" { 2 } else { 1 } {
                    return Err(Diagnostic::new(format!("{name} の引数を確認してください")));
                }
                let graph = self.graph_input(scope, &args[0], name, protected)?;
                let entry = graph::adjacency_item(&graph.ty);
                let mut values = vec![graph];
                if let Some(arg) = args.get(1) {
                    let source =
                        self.graph_sequence(scope, arg, &guarded(protected, &values[0]))?;
                    if !source.ty.is_integer() && !graph::integer_sources(&source.ty) {
                        return Err(Diagnostic::new(
                            "dfs の始点は整数または整数の列にしてください",
                        )
                        .at(arg.site));
                    }
                    values.push(source);
                }
                let weight = entry
                    .as_ref()
                    .and_then(edge_cost)
                    .map(weight_arg)
                    .transpose()?;
                scope.effects.header_features.insert(HeaderFeature::Dfs);
                ordered_with_borrow(scope, &values, Type::named("dfs_result"), true, |ns| {
                    dfs_code(name, ns, entry.is_none(), weight.as_deref())
                })
            }
            "bellman_ford" | "floyd_warshall" => {
                self.negative_paths(scope, node, name, plain, protected)
            }
            _ if negative::handles(
                name,
                args.first().and_then(|arg| receiver_kind(scope, arg)),
            ) =>
            {
                self.negative_query(scope, node, name, plain, protected)
            }
            LCA => {
                if plain && args.is_empty() {
                    scope
                        .effects
                        .header_features
                        .insert(HeaderFeature::TreeQueries);
                    return Ok(Value::new(
                        "::CheckedLowestCommonAncestor{}",
                        Type::named(LCA),
                    ));
                }
                if !types.is_empty()
                    || !(1..=2).contains(&args.len())
                    || kwargs.iter().any(|(key, _)| *key != "root")
                    || args.len() + kwargs.len() > 2
                {
                    return Err(Diagnostic::new(format!(
                        "{name}(tree[, root]) と書いてください"
                    )));
                }
                let root = args.get(1).or_else(|| kwargs.first().map(|(_, arg)| arg));
                self.dispatch_tree(scope, &args[0], root, protected)
            }
            "to_edge_list" | "write_graph" => self.dispatch_edges(
                scope,
                name,
                args,
                types,
                kwargs.iter().map(|(k, v)| (*k, v)),
                protected,
            ),
            "kruskal" => {
                if kwargs.iter().any(|(key, _)| *key != "index_base")
                    || types.len() > 1
                    || (args.len() != 2 && !(args.len() == 1 && plain))
                {
                    return Err(kruskal_error());
                }
                self.dispatch_kruskal(
                    scope,
                    args,
                    types.first().copied(),
                    expected,
                    kwargs.first().map(|(_, arg)| arg),
                    protected,
                )
            }
            "is_spanning_tree" => {
                if !plain || args.len() != 1 {
                    return Err(Diagnostic::new("is_spanning_tree() は引数を取りません"));
                }
                let value = self.expr(scope, &args[0], None, protected)?;
                if value.ty.name != FOREST {
                    return Err(unsupported(name));
                }
                Ok(Value::new(
                    format!("({}).is_spanning_tree()", value.code),
                    Type::named("bool"),
                ))
            }
            _ => {
                let arity = match name {
                    "size" => 0,
                    "depth" | "root_distance" => 1,
                    _ => 2,
                };
                if !plain || args.len() != arity + 1 {
                    return Err(Diagnostic::new(format!(
                        "lowest_common_ancestor の {name} の引数を確認してください"
                    )));
                }
                self.dispatch_lca_query(scope, name, node, protected)
            }
        }
    }

    fn graph_sequence(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let default = (matches!(arg.kind, E::Array) && arg.args.is_empty())
            .then(|| vector(Type::named("i64")));
        self.expr(scope, arg, default.as_ref(), protected)
    }

    fn filtered_graph(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        expected: Option<&Type>,
        protected: &BTreeSet<String>,
        (name, count): (&str, usize),
    ) -> Result<Value> {
        let args = &node.args;
        let mut graph = self.graph_input(scope, &args[0], name, protected)?;
        if let Some(item) = graph::adjacency_item(&graph.ty) {
            let weight = edge_cost(&item)
                .cloned()
                .unwrap_or_else(|| Type::named("i64"));
            graph.code = format!(
                "::ac_graph_detail::checked_to_graph<{}>({}, true)",
                cpp(&weight)?,
                graph.code
            );
            graph.ty = if weight.name == "i64" {
                Type::named("graph")
            } else {
                Type::new("graph", vec![weight])
            };
        }
        let mut guard = guarded(protected, &graph);
        let mut values = Vec::new();
        let empty = vector(Type::named("i64"));
        for arg in &args[1..=count] {
            values.push(self.expr(
                scope,
                arg,
                super::utility::empty_array(arg).then_some(&empty),
                &guard,
            )?);
        }
        guard.extend(values.iter().flat_map(|v| v.origins.iter().cloned()));
        let pred = &args[1 + count];
        let vertex = Type::named("i32");
        let types = [
            vertex.clone(),
            vertex.clone(),
            graph::weight(&graph.ty),
            vertex,
        ];
        let (predicate, ret) = if self.is_local_arrow(scope, pred) {
            self.arrow_callback(scope, pred, &types, &guard, false)?
        } else {
            let callback = self.expr(scope, pred, None, &guard)?;
            if callback.ty.name != "function" {
                return Err(Diagnostic::new(
                    "通行条件には (u, v, weight, id) => bool を渡してください",
                )
                .at(pred.site));
            }
            self.named_callback(scope, pred, &types)?
        };
        if ret.name != "bool" {
            return Err(Diagnostic::new("通行条件は bool を返してください").at(pred.site));
        }
        scope.effects.uses_graph_path = true;
        let Some(operation) = name.strip_suffix("_if") else {
            let ty = graph.ty.clone();
            return ordered_with_borrow(
                scope,
                &[graph, Value::new(predicate, Type::named("function"))],
                ty,
                true,
                |ns| format!("{}.filtered_edges({})", ns[0], ns[1]),
            );
        };
        if let Some(limit) = args.get(count + 2) {
            values.push(self.expr(scope, limit, None, &guard)?);
        }
        // Snapshot endpoints and limits before the first invocation of the
        // predicate. Use the ordinary algorithm for all result and range checks.
        let g = scope.fresh("graph_if");
        let kept = scope.fresh("graph_if");
        let test = scope.fresh("graph_if");
        let mut lines = vec![format!("auto&& {g} = {};", graph.code)];
        let mut bound = vec![super::reference::resolved(
            args[0].site,
            Value::new(&kept, graph.ty),
        )];
        for (i, v) in values.into_iter().enumerate() {
            let local = scope.fresh("graph_if");
            lines.push(format!("auto {local} = {};", v.code));
            let site = args[1 + i + usize::from(i >= count)].site;
            bound.push(super::reference::resolved(site, Value::new(local, v.ty)));
        }
        lines.insert(1 + count, format!("auto {test} = {predicate};"));
        lines.push(format!("auto {kept} = {g}.filtered_edges({test});"));
        let call = Expr {
            site: node.site,
            kind: E::Call {
                name: operation,
                method: true,
                types: vec![],
            },
            args: bound,
        };
        let result = self.expr(scope, &call, expected, protected)?;
        Ok(Value::new(
            format!(
                "([&]() {{ {} return {}; }}())",
                lines.join(" "),
                result.code
            ),
            result.ty,
        ))
    }

    pub(super) fn graph_input(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let value = if matches!(name, "bellman_ford" | "floyd_warshall") && weighted_empty(arg) {
            let pair = Type::new("pair", vec![Type::named("i64"); 2]);
            let ty = vector(vector(pair));
            let rows = vec!["{}"; arg.args.len()].join(", ");
            let value = Value::new(format!("{}{{{rows}}}", cpp(&ty)?), ty);
            self.record(arg, &value);
            value
        } else if matches!(arg.kind, E::Array) {
            self.adjacency_literal(scope, arg, protected)?
        } else {
            self.expr(scope, arg, None, protected)?
        };
        if value.ty.name != "graph" && graph::adjacency_item(&value.ty).is_none() {
            return Err(Diagnostic::new(format!(
                "{name} には graph または数値の重みを持つ隣接リストを渡してください"
            ))
            .at(arg.site));
        }
        Ok(value)
    }

    fn dispatch_tree(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        root: Option<&Expr<'_>>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let default = weighted_empty(arg).then(|| vector(vector(Type::named("i64"))));
        let tree = self.expr(scope, arg, default.as_ref(), protected)?;
        let entry = graph::adjacency_item(&tree.ty);
        let native = tree.ty.name == "graph";
        if !native && entry.is_none() {
            return Err(Diagnostic::new(
                "lowest_common_ancestor の木には graph または隣接リストを渡してください",
            )
            .at(arg.site));
        }
        let cost = if native {
            cost(&tree.ty)
        } else {
            entry
                .as_ref()
                .and_then(edge_cost)
                .cloned()
                .unwrap_or_else(|| Type::named("i64"))
        };
        let distance = negative::distance(&cost);
        let weight = weight_arg(&cost)?;
        let convert = !native
            && (!weight.is_empty()
                || tree.ty.name != "vec"
                || tree.ty.args[0].name != "vec"
                || entry.is_some_and(|item| item.name == "tuple"));
        let root = if let Some(node) = root {
            let value = self.expr(scope, node, None, &guarded(protected, &tree))?;
            if !value.ty.is_integer() {
                return Err(Diagnostic::new(
                    "lowest_common_ancestor の根は整数にしてください",
                ));
            }
            if ordinary(&value.ty) {
                value
            } else {
                Value::new(
                    format!(
                        "static_cast<int>(::kuma_rt::checked_vector_index({}, std::numeric_limits<int>::max(), false, \"lowest_common_ancestor: root out of range\"))",
                        value.code
                    ),
                    Type::named("i32"),
                )
            }
        } else {
            Value::new("0", Type::named("i32"))
        };
        scope
            .effects
            .header_features
            .insert(HeaderFeature::TreeQueries);
        let (result, target) = if distance.name != "i64" {
            let helper = self.helper(
                scope,
                arg.site,
                "exact_ancestor",
                "exact_ancestor",
                negative::exact_ancestor,
            );
            let sum = negative::sum(&distance)?;
            (Type::new(LCA, vec![distance]), format!("{helper}<{sum}>"))
        } else {
            (
                Type::named(LCA),
                "::CheckedLowestCommonAncestor".to_string(),
            )
        };
        ordered_with_borrow(scope, &[tree, root], result, true, |ns| {
            let source = if convert {
                format!(
                    "::ac_graph_detail::checked_to_graph{weight}({}, false)",
                    ns[0]
                )
            } else {
                ns[0].clone()
            };
            format!("{target}({source}, {})", ns[1])
        })
    }

    fn dispatch_lca_query(
        &mut self,
        scope: &mut Scope,
        name: &str,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let probes = if name == "size" { 4 } else { 0 };
        let owner = self.receiver_with_probes(scope, node, &args[0], protected, probes)?;
        if owner.ty.name != LCA {
            return Err(unsupported(name));
        }
        let exact = !owner.ty.args.is_empty();
        let distance = matches!(name, "root_distance" | "distance_cost");
        let result = if distance {
            cost(&owner.ty)
        } else {
            Type::named("i32")
        };
        let protected = guarded(protected, &owner);
        let mut values = vec![owner];
        for arg in &args[1..] {
            let value = self.expr(scope, arg, None, &protected)?;
            if !value.ty.is_integer() {
                return Err(Diagnostic::new(format!(
                    "{name} の頂点・移動回数は整数にしてください"
                )));
            }
            values.push(snapshot(value)?);
        }
        ordered_with_borrow(scope, &values, result.clone(), true, |ns| {
            let recv = &ns[0];
            let storage = if exact {
                format!("{recv}.first")
            } else {
                recv.clone()
            };
            let checked = |vertex: &str| {
                format!("::ac_graph_detail::checked_distance_vertex({vertex}, {storage}.size())")
            };
            if exact && distance {
                let message =
                    format!("\"lowest_common_ancestor: distance does not fit in {result}\"");
                let from = checked(&ns[1]);
                if name == "root_distance" {
                    return format!("{recv}.second[{from}].value({message})");
                }
                let to = checked(&ns[2]);
                return format!(
                    "([&]() {{ const int from = {from}, to = {to}; auto ancestor = {storage}.query(from, to); \
                    auto sum = {recv}.second[from] - {recv}.second[ancestor]; \
                    sum += {recv}.second[to] - {recv}.second[ancestor]; return sum.value({message}); }}())"
                );
            }
            let mut indices = ns[1..].to_vec();
            for (i, index) in indices.iter_mut().enumerate() {
                if !ordinary(&values[i + 1].ty) && (i == 0 || name != "kth_ancestor") {
                    *index = checked(index);
                }
            }
            format!("{storage}.{name}({})", indices.join(", "))
        })
    }

    fn graph_index_base(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let base = self.expr(scope, arg, None, protected)?;
        if !base.ty.is_integer() {
            return Err(Diagnostic::new("index_base は整数にしてください").at(arg.site));
        }
        snapshot(base)
    }

    fn dispatch_edges<'n, 'src: 'n>(
        &mut self,
        scope: &mut Scope,
        name: &str,
        args: &'n [Expr<'src>],
        types: &[&str],
        kwargs: impl Iterator<Item = (&'src str, &'n Expr<'src>)>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let writing = name == "write_graph";
        if writing && scope.observing {
            return Err(Diagnostic::new("照会中にグラフの出力はできません"));
        }
        let endpoint = if let [ty] = types {
            let ty = parse_type(ty)?;
            if !ty.is_integer() {
                return Err(Diagnostic::new(format!(
                    "{name} の端点型には整数型を指定してください"
                )));
            }
            ty
        } else {
            Type::named("i64")
        };
        let invalid = || Diagnostic::new(format!("{name} の入力とオプションを確認してください"));
        let keys: &[&str] = if writing {
            &["index_base", "with_cost", "with_id"]
        } else {
            &["index_base", "with_id"]
        };
        if types.len() > 1 || !(1..=keys.len() + 1).contains(&args.len()) {
            return Err(invalid());
        }
        // Evaluate in source order, then bind the snapshots to the C++ parameter order.
        let mut options: Vec<_> = keys.iter().copied().zip(&args[1..]).collect();
        for (key, value) in kwargs {
            if !keys.contains(&key) || options.iter().any(|(k, _)| *k == key) {
                return Err(invalid());
            }
            options.push((key, value));
        }
        let graph = self.expr(scope, &args[0], None, protected)?;
        if graph.ty.name != "graph" {
            return Err(
                Diagnostic::new(format!("{name} の入力は graph にしてください")).at(args[0].site),
            );
        }
        let id = if writing {
            None
        } else {
            options
                .iter()
                .position(|(k, _)| *k == "with_id")
                .map(|i| options.remove(i).1)
        };
        let with_id = match id {
            None => false,
            Some(arg) => match arg.kind {
                E::Literal { ty: "bool", raw } => raw == "true",
                _ => {
                    return Err(Diagnostic::new(
                        "with_id には true または false を直接指定してください",
                    )
                    .at(arg.site));
                }
            },
        };
        let weight = cost(&graph.ty);
        let mut values = vec![graph];
        let mut guard = guarded(protected, &values[0]);
        let mut base = "long long".to_owned();
        let mut positions = [None; 3];
        for (key, arg) in options {
            let value = if key == "index_base" {
                let v = self.graph_index_base(scope, arg, &guard)?;
                base = cpp(&v.ty)?;
                v
            } else {
                let v = self.expr(scope, arg, None, &guard)?;
                if v.ty.name != "bool" {
                    return Err(
                        Diagnostic::new(format!("{key} は bool にしてください")).at(arg.site)
                    );
                }
                snapshot(v)?
            };
            positions[keys.iter().position(|k| *k == key).unwrap()] = Some(values.len());
            guard.extend(value.origins.iter().cloned());
            values.push(value);
        }
        let suffix = if with_id || !types.is_empty() {
            let id = if with_id { ", true" } else { "" };
            format!("<{}, {base}, {}{id}>", cpp(&weight)?, cpp(&endpoint)?)
        } else {
            String::new()
        };
        let result = if writing {
            Type::named("void")
        } else {
            let mut fields = vec![endpoint.clone(), endpoint, weight];
            if with_id {
                fields.push(Type::named("i32"));
            }
            vector(Type::new("tuple", fields))
        };
        scope.effects.uses_graph_path = true;
        scope
            .effects
            .header_features
            .insert(HeaderFeature::GraphOutput);
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let options = positions.map(|i| i.map(|p| ns[p].as_str()));
            let [base, cost, id] = options;
            if writing {
                format!(
                    "::ac_graph_detail::checked_write_graph{suffix}(std::cout, {}, {}, {}, {})",
                    ns[0],
                    base.unwrap_or("1LL"),
                    cost.unwrap_or("true"),
                    id.unwrap_or("false")
                )
            } else {
                format!(
                    "::ac_graph_detail::checked_to_edge_list{suffix}({}, {})",
                    ns[0],
                    base.unwrap_or("0LL")
                )
            }
        })
    }

    fn dispatch_kruskal(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        explicit: Option<&str>,
        expected: Option<&Type>,
        base: Option<&Expr<'_>>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let first = if args.len() == 1 && matches!(args[0].kind, E::Array) {
            self.graph_input(scope, &args[0], "kruskal", protected)?
        } else {
            self.expr(scope, &args[0], None, protected)?
        };
        if first.ty.name == "graph" || args.len() == 1 {
            if args.len() != 1 {
                return Err(Diagnostic::new("kruskal(g) と書いてください"));
            }
            let (source, weights) = if first.ty.name == "graph" {
                (first.code, first.ty.args)
            } else {
                let entry = graph::adjacency_item(&first.ty).ok_or_else(kruskal_error)?;
                let weight = edge_cost(&entry)
                    .cloned()
                    .unwrap_or_else(|| Type::named("i64"));
                let suffix = weight_arg(&weight)?;
                let source = format!(
                    "::ac_graph_detail::checked_to_graph{suffix}({}, false)",
                    first.code
                );
                (
                    source,
                    if ordinary(&weight) {
                        vec![]
                    } else {
                        vec![weight]
                    },
                )
            };
            scope.effects.header_features.insert(HeaderFeature::Kruskal);
            return Ok(Value::new(
                format!("::ac_graph_detail::checked_kruskal({source})"),
                Type::new(FOREST, weights),
            ));
        }
        if !first.ty.is_integer() {
            return Err(Diagnostic::new("kruskal の頂点数は整数にしてください").at(args[0].site));
        }
        // A bare forest is the canonical spelling of an i64-weighted forest.
        // Only the edge-list overload takes its weight from the result context.
        let declared = explicit.map(parse_type).transpose()?.or_else(|| {
            expected.filter(|ty| ty.name == FOREST).map(|ty| {
                ty.args
                    .first()
                    .cloned()
                    .unwrap_or_else(|| Type::named("i64"))
            })
        });
        let arg = &args[1];
        let default = (matches!(arg.kind, E::Array) && arg.args.is_empty()).then(|| {
            vector(Type::new(
                "tuple",
                vec![
                    Type::named("i64"),
                    Type::named("i64"),
                    declared.clone().unwrap_or_else(|| Type::named("i64")),
                ],
            ))
        });
        let mut edges = self.expr(scope, arg, default.as_ref(), &guarded(protected, &first))?;
        let invalid = || {
            Diagnostic::new("kruskal の辺は (u, v[, cost[, id]]) と書き、端点とIDは整数、重みは結果型に合わせてください").at(arg.site)
        };
        if !matches!(
            edges.ty.name.as_str(),
            "vec"
                | "array"
                | "list"
                | "deque"
                | "SortedList"
                | "set"
                | "dict"
                | "multiset"
                | "multimap"
                | "unordered_set"
                | "unordered_map"
                | "unordered_multiset"
                | "unordered_multimap"
                | "window_row"
                | "enumerate_view"
                | "zip_view"
                | "product_view"
        ) {
            return Err(invalid());
        }
        let item = edges.ty.loop_element().map_err(|_| invalid())?;
        let source = item.args.get(2);
        let weight = declared
            .or_else(|| source.filter(|t| !ordinary(t)).cloned())
            .unwrap_or_else(|| Type::named("i64"));
        if !matches!(item.name.as_str(), "pair" | "tuple")
            || !(2..=4).contains(&item.args.len())
            || !item.args[..2].iter().all(Type::is_integer)
            || !weight.is_numeric()
            || item.args.get(3).is_some_and(|id| !id.is_integer())
            || source.is_some_and(|t| *t != weight && !(weight.is_integer() && t.is_integer()))
        {
            return Err(invalid());
        }
        if edges.ty.name == "SortedList" {
            edges.code = format!("({}).snapshot()", edges.code);
            edges.ty = vector(item);
        }
        let check_length = matches!(
            edges.ty.name.as_str(),
            "enumerate_view" | "zip_view" | "product_view"
        );
        let mut values = vec![snapshot(first)?, edges];
        if let Some(arg) = base {
            values.push(self.graph_index_base(scope, arg, &guarded(protected, &values[1]))?);
        }
        let routine = format!("::ac_graph_detail::checked_kruskal<{}>", cpp(&weight)?);
        let result = if weight.name == "i64" {
            Type::named(FOREST)
        } else {
            Type::new(FOREST, vec![weight])
        };
        scope.effects.header_features.insert(HeaderFeature::Kruskal);
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let call = format!("{routine}({})", ns.join(", "));
            if !check_length {
                return call;
            }
            let max = "std::numeric_limits<int>::max()";
            format!(
                "([&]() {{ if (::kuma_rt::bounded_sequence_length({}, static_cast<::i128>({max}) + 1) > {max}) throw std::length_error(\"kruskal: too many edges\"); return {call}; }}())",
                ns[1]
            )
        })
    }
}

fn kruskal_error() -> Diagnostic {
    Diagnostic::new("kruskal(n, edges[, index_base=整数]) と書いてください")
}

fn dfs_code(name: &str, params: &[String], native: bool, weight: Option<&str>) -> String {
    if native {
        return format!("::ac_graph_detail::checked_{name}({})", params.join(", "));
    }
    let limit = r#"if (input.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2)) throw std::out_of_range("dfs: too many vertices for timestamps"); "#;
    let source = &params[0];
    if let Some(weight) = weight {
        let limit = limit.replace("input.size()", &format!("{source}.size()"));
        let mut args = params.to_vec();
        args[0] = format!("::ac_graph_detail::checked_to_graph{weight}({source}, true)");
        return format!(
            "([&]() {{ {limit}return ::ac_graph_detail::checked_{name}({}); }}())",
            args.join(", ")
        );
    }
    let (starts, call) = if let Some(start) = params.get(1) {
        (
            format!(
                "auto starts = ::ac_graph_detail::checked_path_sources({start}, n, \"dfs: invalid source\"); "
            ),
            "::dfs(::to_graph(adjacency, true), starts)",
        )
    } else {
        (String::new(), "::dfs_forest(::to_graph(adjacency, true))")
    };
    format!(
        "([&]() {{ const auto& input = {source}; {limit}int n = static_cast<int>(input.size()); {starts}\
             std::vector<std::vector<int>> adjacency(n); \
             int v = 0; for (const auto& row : input) {{ for (auto to : row) {{ \
             adjacency[v].push_back(::ac_graph_detail::checked_distance_vertex(to, n, \"dfs: invalid neighbor\")); }} ++v; }} \
             return {call}; }}())"
    )
}
