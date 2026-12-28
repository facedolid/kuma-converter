//! Distance and path shorthand calls. The receiver's lifetime covers both
//! endpoint evaluations. The endpoints themselves must be snapshots except
//! for the adjacency overload of the two distance-only BFS calls.
use super::{
    Checker, Result,
    graph::{adjacency_item, cpp, integer_sources, ints, vector, weight},
};
use crate::{
    Diagnostic, Type, input,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "bfs_path" | "bfs_dist" | "zero_one_bfs_dist" | "dijkstra_path" | "dijkstra_dist"
    )
}

impl Checker<'_> {
    pub(super) fn read_adjacency(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let tree = name == "read_tree";
        let weighted = name == "read_weighted_graph";
        let valid = if tree {
            node.args.len() == 1
        } else {
            (2..=3).contains(&node.args.len())
        };
        if !valid || matches!(&node.kind,E::Call{types,..} if !types.is_empty()) {
            let signature = if tree { "n" } else { "n, m[, directed]" };
            return Err(Diagnostic::new(format!(
                "{name}({signature}) と書いてください"
            )));
        }
        let values = node
            .args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        let op = if weighted {
            "read_weighted_graph"
        } else {
            "read_graph"
        };
        if values.iter().take(2).any(|v| !v.ty.is_integer())
            || values.get(2).is_some_and(|v| v.ty.name != "bool")
        {
            return Err(Diagnostic::new(format!(
                "{op} の頂点数と辺数は整数、directed はboolにしてください"
            )));
        }
        let item = if weighted {
            Type::new("pair", vec![Type::named("i32"), Type::named("i64")])
        } else {
            Type::named("i32")
        };
        let result = vector(vector(item));
        let storage = cpp(&result)?;
        let mut reader = snapshots(scope, &values, result, |args| {
            let n = &args[0];
            let m = if tree {
                "n > 0 ? n - 1 : 0".to_owned()
            } else {
                format!("kuma_rt::checked_input_dimension({})", args[1])
            };
            let directed = args.get(2).map_or("false", String::as_str);
            let (cost, verb, suffix) = if weighted {
                (
                    "auto cost = kuma_rt::read<long long>(); ",
                    "emplace_back",
                    ", cost",
                )
            } else {
                ("", "push_back", "")
            };
            format!(
                "([&]() {{ int n = kuma_rt::checked_input_dimension({n}); int m = {m}; {storage} graph(n); \
                     for (int edge = 0; edge < m; ++edge) {{ auto u = kuma_rt::read<long long>(); auto v = kuma_rt::read<long long>(); \
                     {cost}if (u < 1 || u > n || v < 1 || v > n) throw std::out_of_range(\"{op}: endpoint must be 1..n\"); \
                     --u; --v; graph[u].{verb}(static_cast<int>(v){suffix}); if (!{directed}) graph[v].{verb}(static_cast<int>(u){suffix}); \
                     }} return graph; }}())"
            )
        })?;
        reader.code = input::guard(self.options.filename, node.site, &reader.code);
        Ok(reader)
    }

    pub(super) fn path_alias(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let path = name.ends_with("_path");
        let dijkstra = name.starts_with("dijkstra");
        let binary = name == "zero_one_bfs_dist";
        if node.args.len() != if path { 3 } else { 2 }
            || matches!(&node.kind,E::Call{types,..} if !types.is_empty())
        {
            let kind = if dijkstra {
                "graph または重み付き隣接リスト"
            } else if binary {
                "重み付き隣接リスト"
            } else {
                "グラフ"
            };
            let end = if path { ", 終点" } else { "" };
            return Err(Diagnostic::new(format!(
                "{name}({kind}, 始点{end}) と書いてください"
            )));
        }
        let first = &node.args[0];
        let graph = if matches!(first.kind, E::Array) {
            self.adjacency_with_default(scope, first, protected, binary || dijkstra)?
        } else {
            self.expr(scope, first, None, protected)?
        };
        let native = graph.ty.name == "graph";
        let edge = adjacency_item(&graph.ty);
        if !native && edge.is_none() {
            return Err(Diagnostic::new(format!(
                "{name} には graph または数値の重みを持つ隣接リストを渡してください"
            ))
            .at(first.site));
        }
        let edge_cost = edge.as_ref().and_then(|t| t.args.get(1));
        let weighted = native || edge_cost.is_some();
        if !weighted && dijkstra {
            return Err(Diagnostic::new(format!(
                "{name} には graph または重み付き隣接リストを渡してください"
            )));
        }
        if !weighted && binary {
            return Err(Diagnostic::new(
                "zero_one_bfs_dist には整数の頂点IDと数値の重みを持つ隣接リストを渡してください",
            ));
        }
        let multiple = !path && !binary && !dijkstra;
        let source = &node.args[1];
        let hint = (multiple && matches!(source.kind, E::Array) && source.args.is_empty())
            .then(|| vector(Type::named("i64")));
        let mut guard = protected.clone();
        guard.extend(graph.origins.iter().cloned());
        let mut endpoints = vec![self.expr(scope, source, hint.as_ref(), &guard)?];
        if path {
            endpoints.push(self.expr(scope, &node.args[2], None, &guard)?);
        }
        let invalid_end = path && !endpoints[1].ty.is_integer();
        let alias = !dijkstra && (native || weighted && !binary);
        let target_error = || Diagnostic::new(format!("{name} の終点は整数にしてください"));
        if invalid_end && !weighted {
            return Err(target_error());
        }
        let start = &endpoints[0].ty;
        if !(start.is_integer() || multiple && integer_sources(start)) {
            if alias {
                return Err(
                    Diagnostic::new(format!("{name} の始点の型を確認してください")).at(source.site),
                );
            }
            if multiple {
                return Err(
                    Diagnostic::new("bfs_dist の始点は整数または整数の列にしてください")
                        .at(source.site),
                );
            }
            return Err(Diagnostic::new(format!(
                "{name} の始点は整数にしてください"
            )));
        }
        if invalid_end {
            return Err(if alias {
                target_error().at(node.args[2].site)
            } else {
                target_error()
            });
        }
        scope.effects.uses_graph_path = true;
        let cost = edge_cost.cloned().unwrap_or_else(|| weight(&graph.ty));
        let mut output = if path {
            ints()
        } else {
            vector(Type::named("i64"))
        };
        let (storage, owner, call) = if dijkstra {
            let owner = scope.fresh("dijkstra_graph");
            let mut actual = owner.clone();
            let routine = match cost.name.as_str() {
                "i128" | "u64" | "u128" => {
                    let wide = cost.name == "u128";
                    let ty = Type::named(if wide { "u128" } else { "i128" });
                    if !path {
                        output = vector(if wide {
                            Type::new("pair", vec![Type::named("bool"), ty.clone()])
                        } else {
                            ty.clone()
                        });
                    }
                    scope.effects.add("WIDE_DIJKSTRA");
                    if !native {
                        actual = format!(
                            "::ac_graph_detail::checked_to_graph<{}>({owner}, true)",
                            cpp(&cost)?
                        );
                    }
                    format!("::kuma_rt::wide_dijkstra_alias<{}, {path}>", cpp(&ty)?)
                }
                _ => {
                    if !path && matches!(cost.name.as_str(), "ld" | "f64") {
                        output = vector(cost.clone());
                    }
                    if native || cost.name == "u32" {
                        if !native {
                            actual = format!(
                                "::ac_graph_detail::checked_to_graph<unsigned int>({owner}, true)"
                            );
                        }
                        let helper = self.helper(
                            scope,
                            node.site,
                            "dijkstra_alias",
                            "dijkstra_alias",
                            dijkstra_alias,
                        );
                        format!("{helper}<{path}>")
                    } else if path {
                        "::ac_graph_detail::checked_dijkstra_adjacency<true>".into()
                    } else {
                        "::ac_graph_detail::checked_dijkstra_dist".into()
                    }
                }
            };
            ("auto&&", owner, format!("{routine}({actual}, "))
        } else if alias {
            let helper = self.helper(scope, node.site, "bfs_alias", "bfs_alias", bfs_alias);
            let owner = scope.fresh("bfs_graph");
            let actual = if native {
                owner.clone()
            } else {
                let ty = if matches!(cost.name.as_str(), "i32" | "i64") {
                    String::new()
                } else {
                    format!("<{}>", cpp(&cost)?)
                };
                format!("::ac_graph_detail::checked_to_graph{ty}({owner}, true)")
            };
            (
                "const auto&",
                owner,
                format!("{helper}<{path}, {binary}>({actual}, "),
            )
        } else if path {
            ("auto&&", scope.fresh("path_graph"), String::new())
        } else {
            endpoints.insert(0, graph);
            return ordered_with_borrow(scope, &endpoints, output, true, |args| {
                adjacency_bfs(name, &args[0], &args[1..])
            });
        };
        let result = snapshots(scope, &endpoints, output, |ns| {
            if call.is_empty() {
                adjacency_bfs(name, &owner, ns)
            } else {
                format!("{call}{})", ns.join(", "))
            }
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ {storage} {owner} = {}; return {}; }}())",
                graph.code, result.code
            ),
            result.ty,
        ))
    }
}

fn adjacency_bfs(name: &str, input: &str, args: &[String]) -> String {
    let mut body = format!(
        "([&]() {{ const auto& input = {input}; \
        if (input.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) \
        throw std::out_of_range(\"{name}: too many vertices\"); int n = static_cast<int>(input.size()); "
    );
    let source = &args[0];
    if name == "bfs_dist" {
        body.push_str(&format!("auto starts = ::ac_graph_detail::checked_path_sources({source}, n, \"bfs_dist: invalid source\"); "));
    } else {
        body.push_str(&format!("int source = ::ac_graph_detail::checked_distance_vertex({source}, n, \"{name}: invalid source\"); "));
    }
    if name == "zero_one_bfs_dist" {
        body.push_str("Graph<long long> graph(n, true); int v = 0; for (const auto& row : input) { for (const auto& [to, cost] : row) { \
            const int target = ::ac_graph_detail::checked_distance_vertex(to, n, \"zero_one_bfs_dist: invalid neighbor\"); \
            if (cost != 0 && cost != 1) throw std::invalid_argument(\"zero_one_bfs_dist: edge weight must be 0 or 1\"); \
            graph.add_edge(v, target, static_cast<long long>(cost)); } ++v; } auto result = ::zero_one_bfs(graph, source); ");
    } else {
        if let Some(target) = args.get(1) {
            body.push_str(&format!("int target = ::ac_graph_detail::checked_distance_vertex({target}, n, \"bfs_path: invalid target\"); "));
        }
        let starts = if name == "bfs_path" {
            "source"
        } else {
            "starts"
        };
        body.push_str(&format!("std::vector<std::vector<int>> adjacency(n); int v = 0; for (const auto& row : input) {{ for (auto to : row) {{ \
            adjacency[v].push_back(::ac_graph_detail::checked_distance_vertex(to, n, \"{name}: invalid neighbor\")); }} ++v; }} \
            auto result = ::bfs(::to_graph(adjacency, true), {starts}); "));
    }
    body.push_str(if name == "bfs_path" {
        "return result.path_to(target); }())"
    } else {
        "for (auto& d : result.dist) if (d == result.inf) d = -1; return result.dist; }())"
    });
    body
}

fn dijkstra_alias(name: &str) -> String {
    format!(
        r#"template<bool WithPath, class Cost, class Target = int>
static auto {name}(const ::ac_graph_detail::CheckedGraphAs<Cost>& graph,
        auto source, Target target = 0) {{
    using ::ac_graph_detail::checked_distance_vertex;
    const int s = checked_distance_vertex(source, graph.size(),
        WithPath ? "dijkstra_path: invalid source" : "dijkstra_dist: invalid source");
    if constexpr (WithPath) target = checked_distance_vertex(target, graph.size(), "dijkstra_path: invalid target");
    const auto paths = [&]() {{
        if constexpr (std::floating_point<Cost>) return ::ac_graph_detail::checked_real_dijkstra(graph, s);
        else return ::ac_graph_detail::checked_dijkstra(graph, s);
    }}();
    if constexpr (WithPath) return paths.path_to(static_cast<int>(target));
    else {{
        std::vector<std::conditional_t<std::floating_point<Cost>, Cost, long long>> out;
        out.reserve(paths.size());
        for (int v = 0; v < paths.size(); ++v) {{
            auto [found, distance] = paths.distance(v);
            out.push_back(found ? distance : -1);
        }}
        return out;
    }}
}}"#
    )
}

fn bfs_alias(name: &str) -> String {
    format!(
        r#"template<bool WithPath, bool ZeroOne, class Target = int>
static auto {name}(const auto& graph, const auto& sources, Target target = 0) {{
    if constexpr (WithPath) target = ::ac_graph_detail::checked_distance_vertex(target, graph.size(), "bfs_path: invalid target");
    const auto paths = [&]() {{
        if constexpr (ZeroOne) return ::ac_graph_detail::checked_zero_one_bfs(graph, sources);
        else return ::ac_graph_detail::checked_bfs(graph, sources);
    }}();
    if constexpr (WithPath) return paths.path_to(static_cast<int>(target));
    else {{
        std::vector<long long> out;
        out.reserve(paths.size());
        for (int v = 0; v < paths.size(); ++v) {{
            auto [found, distance] = paths.distance(v);
            out.push_back(found ? static_cast<long long>(distance) : -1);
        }}
        return out;
    }}
}}"#
    )
}
