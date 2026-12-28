//! Non-negative shortest paths and graph lookups. A graph subscript and
//! adjacent(v) both produce an owning edge list.
use super::{
    Checker, Result,
    dispatch_graph::receiver_kind,
    graph::{adjacency_item, cpp, integer_sources, ints, vector, weight},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow},
};
use std::collections::BTreeSet;

const PATH: &str = "shortest_path_result";
pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }) = node.kind else {
        return false;
    };
    if matches!(name, "bfs" | "dijkstra" | "zero_one_bfs") {
        return true;
    }
    if !method {
        return false;
    }
    let receiver = node.args.first().and_then(|arg| receiver_kind(scope, arg));
    if super::graph_reader::produces_graph(scope, &node.args[0]) {
        return matches!(name, "size" | "empty" | "adjacent" | "reversed");
    }
    if receiver == Some("reversed") {
        return matches!(name, "size" | "empty" | "adjacent" | "reversed")
            && handles(scope, &node.args[0]);
    }
    match receiver {
        Some("graph" | "graph_from_edges" | "to_graph" | "graph_from_grid") => {
            matches!(name, "size" | "empty" | "adjacent" | "reversed")
        }
        Some("dfs_result" | "dfs" | "dfs_forest") => {
            matches!(name, "reachable" | "is_ancestor" | "path_to")
        }
        Some(PATH | "dijkstra" | "bfs" | "zero_one_bfs") => matches!(
            name,
            "size"
                | "reachable"
                | "negative"
                | "well_defined"
                | "distance"
                | "parent"
                | "parent_edge"
                | "path_to"
                | "edge_path_to"
                | "has_negative_cycle"
        ),
        _ => false,
    }
}

pub(super) fn adjacent(scope: &mut Scope, graph: Value, index: Value) -> Result<Value> {
    if !index.ty.is_integer() {
        return Err(Diagnostic::new(format!(
            "{} の adjacent の引数型を確認してください",
            graph.ty
        )));
    }
    let int = Type::named("i32");
    let edges = vector(Type::new(
        "tuple",
        vec![int.clone(), int.clone(), weight(&graph.ty), int],
    ));
    ordered_with_borrow(scope, &[graph, snapshot(index)?], edges, true, |n| {
        format!("{}.adjacent({})", n[0], n[1])
    })
}

impl Checker<'_> {
    pub(super) fn graph_query(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, plain) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.is_empty()),
            E::KeywordCall { name, .. } => (*name, false),
            _ => unreachable!(),
        };
        if matches!(name, "dijkstra" | "zero_one_bfs" | "bfs") {
            return self.shortest_graph_paths(scope, node, name, plain, protected);
        }
        let (owner, args) = node.args.split_first().unwrap();
        let path = matches!(
            receiver_kind(scope, owner),
            Some(PATH | "dijkstra" | "bfs" | "zero_one_bfs")
        );
        let probes = match name {
            "reachable" | "path_to" if !path => 1,
            "size" if path => 5,
            "size" | "empty" => 3,
            _ => 0,
        };
        let receiver = self.receiver_with_probes(scope, node, owner, protected, probes)?;
        let mut guard = protected.clone();
        guard.extend(receiver.origins.iter().cloned());
        if receiver.ty.name == "graph" {
            if !plain || args.len() != usize::from(name == "adjacent") {
                return Err(Diagnostic::new(format!(
                    "graph の {name} の引数を確認してください"
                )));
            }
            if name == "adjacent" {
                let index = self.expr(scope, &args[0], None, &guard)?;
                return adjacent(scope, receiver, index).map_err(|e| e.at(args[0].site));
            }
            let result = match name {
                "empty" => Type::named("bool"),
                "reversed" => receiver.ty.clone(),
                _ => Type::named("i32"),
            };
            return ordered_with_borrow(scope, &[receiver], result, true, |n| {
                format!("{}.{name}()", n[0])
            });
        }
        if receiver.ty.name == "dfs_result" {
            if !plain || args.len() != if name == "is_ancestor" { 2 } else { 1 } {
                return Err(Diagnostic::new(format!(
                    "{name} の頂点の数を確認してください"
                )));
            }
            let indices = args
                .iter()
                .map(|arg| self.expr(scope, arg, None, &guard))
                .collect::<Result<Vec<_>>>()?;
            if !indices.iter().all(|v| v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{name} の頂点は整数にしてください"
                )));
            }
            let recv = scope.fresh("dfs_result");
            let ty = if name == "path_to" {
                ints()
            } else {
                Type::named("bool")
            };
            let result = crate::value::snapshots(scope, &indices, ty, |ns| {
                let checked=ns.iter().map(|v|format!("static_cast<int>(::kuma_rt::checked_vector_index({v}, {recv}.parent.size(), false, \"dfs: invalid vertex\"))")).collect::<Vec<_>>().join(", ");
                format!("{recv}.{name}({checked})")
            })?;
            return Ok(Value::new(
                format!(
                    "([&]() {{ auto&& {recv} = {}; return {}; }}())",
                    receiver.code, result.code
                ),
                result.ty,
            ));
        }
        if receiver.ty.name != PATH {
            return Err(crate::value::unsupported(name));
        }
        if !plain
            || matches!(name, "negative" | "well_defined" | "has_negative_cycle")
            || args.len() != usize::from(name != "size")
        {
            return Err(Diagnostic::new(format!(
                "{} の {name} の引数を確認してください",
                receiver.ty
            )));
        }
        let result = match name {
            "path_to" | "edge_path_to" => ints(),
            "distance" => Type::new("pair", vec![Type::named("bool"), weight(&receiver.ty)]),
            "reachable" => Type::named("bool"),
            _ => Type::named("i32"),
        };
        let mut operands = vec![receiver];
        let mut wide = false;
        if let [arg] = args {
            let v = self.expr(scope, arg, None, &guard)?;
            if !v.ty.is_integer() {
                return Err(Diagnostic::new("最短路の頂点は整数にしてください"));
            }
            wide = !matches!(v.ty.name.as_str(), "i32" | "i64");
            operands.push(snapshot(v)?);
        }
        ordered_with_borrow(scope, &operands, result, true, |n| {
            let arg = if wide {
                format!(
                    "::ac_graph_detail::checked_distance_vertex({}, {}.size())",
                    n[1], n[0]
                )
            } else {
                n.get(1).cloned().unwrap_or_default()
            };
            format!("{}.{name}({arg})", n[0])
        })
    }

    fn shortest_graph_paths(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        plain: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let limited = name != "bfs" && args.len() == 3;
        if !plain || (!limited && args.len() != 2) {
            return Err(Diagnostic::new(format!(
                "{name}(g, source) と書いてください"
            )));
        }
        let graph = self.graph_input(scope, &args[0], name, protected)?;
        let native = graph.ty.name == "graph";
        let edge = adjacency_item(&graph.ty);
        let cost = if native {
            weight(&graph.ty)
        } else {
            edge.as_ref()
                .and_then(|e| e.args.get(1))
                .cloned()
                .unwrap_or_else(|| Type::named("i64"))
        };
        let multiple = name != "zero_one_bfs";
        let hint = (multiple && empty_array(&args[1])).then(|| vector(Type::named("i64")));
        let mut guard = protected.clone();
        guard.extend(graph.origins.iter().cloned());
        let sources = self.expr(scope, &args[1], hint.as_ref(), &guard)?;
        if !(sources.ty.is_integer() || multiple && integer_sources(&sources.ty)) {
            let expected = if multiple {
                "整数または整数の列"
            } else {
                "整数"
            };
            return Err(
                Diagnostic::new(format!("{name} の始点は{expected}にしてください"))
                    .at(args[1].site),
            );
        }
        scope.effects.uses_graph_path = true;
        let real = matches!(cost.name.as_str(), "f64" | "ld");
        let wide = name == "dijkstra" && matches!(cost.name.as_str(), "u64" | "i128" | "u128");
        let distance = if wide {
            scope.effects.add("WIDE_DIJKSTRA");
            Type::named(if cost.name == "u128" { "u128" } else { "i128" })
        } else if real {
            cost.clone()
        } else {
            Type::named("i64")
        };
        let direct = name == "dijkstra"
            && real
            && graph.ty.name == "vec"
            && graph.ty.args[0].name == "vec"
            && edge.as_ref().is_some_and(|e| e.name == "pair");
        guard.extend(sources.origins.iter().cloned());
        let mut values = vec![graph, sources];
        if limited {
            let limit = self
                .expr(scope, &args[2], None, &guard)?
                .convert(&distance, Context::Implicit)
                .map_err(|e| e.at(args[2].site))?;
            values.push(snapshot(limit)?);
        }
        let weight_arg = super::graph_analysis::weight_arg(edge.as_ref())?;
        let distance_cpp = cpp(&distance)?;
        let output = if name != "bfs" && distance.name != "i64" {
            Type::new(PATH, vec![distance])
        } else {
            Type::named(PATH)
        };
        ordered_with_borrow(scope, &values, output, true, |n| {
            let g = if native || direct {
                n[0].clone()
            } else {
                format!(
                    "::ac_graph_detail::checked_to_graph{weight_arg}({}, true)",
                    n[0]
                )
            };
            if wide {
                return format!(
                    "::kuma_rt::wide_dijkstra<{distance_cpp}>({g}, {})",
                    n[1..].join(", ")
                );
            }
            let routine = if name == "dijkstra" && real {
                "real_dijkstra"
            } else {
                name
            };
            let call = format!("::ac_graph_detail::checked_{routine}({g}, {})", n[1]);
            if !limited {
                return call;
            }
            let bound = &n[2];
            let finite = if real {
                format!(
                    "if (!std::isfinite({bound})) throw std::invalid_argument(\"shortest_path: inf must be finite\"); "
                )
            } else {
                String::new()
            };
            format!(
                "([&]() {{ {finite}if ({bound} <= 0) throw std::invalid_argument(\"shortest_path: inf must be positive\"); auto paths = {call}; for (int v = 0; v < paths.size(); ++v) {{ const auto [reachable, distance] = paths.distance(v); if (reachable && !(distance < {bound})) throw std::overflow_error(\"shortest_path: a reachable distance is not below inf\"); }} return paths; }}())"
            )
        })
    }
}
