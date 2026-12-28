//! Component and ordering queries. Keep the three representations separate:
//! graph values, unweighted adjacency and rows of (vertex, weight) entries.
use super::{
    Checker, Result,
    graph::{self, CC, SCC, cpp, ints, vector},
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

const IDS: &str = "strongly_connected_component_ids";
const GROUPS: &str = "strongly_connected_component_groups";
const ORDER: &str = "topological_order";
const COLORS: &str = "bipartite_colors";
const COMPONENTS: &str = "connected_component_ids";

/// Component IDs/groups, distance arrays and (success, vertices) are owning snapshots.
/// Equality never promotes a field or compares different representations.
pub(super) fn snapshot_type(ty: &Type) -> bool {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("vec", [item]) => {
            matches!(item.name.as_str(), "i32" | "i64" | "string")
                || item == &ints()
                || matches!((item.name.as_str(),item.args.as_slice()), ("tuple",[a,b,c,d]) if a.name=="i32" && b.name=="i32" && c.is_numeric() && d.name=="i32")
        }
        ("pair", [ok, row]) => ok.name == "bool" && row == &ints(),
        _ => false,
    }
}

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        IDS | GROUPS
            | ORDER
            | COLORS
            | COMPONENTS
            | "to_adjacency_list"
            | "condensation_graph"
            | "connected_components"
            | "topological_sort"
            | "bipartite_coloring"
    )
}

pub(super) fn weight_arg(entry: Option<&Type>) -> Result<String> {
    match entry.and_then(|t| t.args.get(1)) {
        Some(ty) if !matches!(ty.name.as_str(), "i32" | "i64") => Ok(format!("<{}>", cpp(ty)?)),
        _ => Ok(String::new()),
    }
}

// The unweighted overload checks before narrowing the vertex to int. Keep
// the row length guard for SCC and the indegree overflow guard for sorting.
fn unweighted(name: &str, source: &str, field: &str) -> String {
    let topo = name == ORDER;
    let indegrees = if topo {
        "std::vector<int> indegree(n); "
    } else {
        ""
    };
    let check = if matches!(name, IDS | GROUPS) {
        format!(
            "if (row.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::out_of_range(\"{name}: too many neighbors\"); "
        )
    } else {
        String::new()
    };
    let vertex =
        format!("::ac_graph_detail::checked_distance_vertex(to, n, \"{name}: invalid neighbor\")");
    let edge = if topo {
        format!(
            "const int target = {vertex}; if (indegree[target] == std::numeric_limits<int>::max()) throw std::out_of_range(\"topological_order: indegree overflow\"); ++indegree[target]; adjacency[v].push_back(target);"
        )
    } else {
        format!("adjacency[v].push_back({vertex});")
    };
    let routine = match name {
        IDS | GROUPS => "strongly_connected_components",
        COMPONENTS => "connected_components",
        COLORS => "bipartite_coloring",
        _ => "topological_sort",
    };
    let call = format!("::{routine}(::to_graph(adjacency, true))");
    let finish = if matches!(name, COLORS | ORDER) {
        format!(
            "auto result = {call}; return std::pair<bool, std::vector<int>>{{result.has_value(), result.value_or(std::vector<int>{{}})}};"
        )
    } else {
        format!("return {call}.{field};")
    };
    format!(
        "([&]() {{ const auto& input = {source}; if (input.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::out_of_range(\"{name}: too many vertices\"); int n = static_cast<int>(input.size()); std::vector<std::vector<int>> adjacency(n); {indegrees}int v = 0; for (const auto& row : input) {{ {check}for (auto to : row) {{ {edge} }} ++v; }} {finish} }}())"
    )
}

impl Checker<'_> {
    pub(super) fn graph_analysis(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        plain: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = node.args.as_slice();
        if matches!(node.kind, E::KeywordCall { .. }) {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        if name == "to_adjacency_list" {
            if !plain || args.len() != 1 {
                return Err(Diagnostic::new(
                    "to_adjacency_list の入力とオプションを確認してください",
                ));
            }
            let value = self.expr(scope, &args[0], None, protected)?;
            if value.ty.name != "graph" {
                return Err(
                    Diagnostic::new("to_adjacency_list の入力は graph にしてください")
                        .at(args[0].site),
                );
            }
            scope.effects.uses_graph_path = true;
            return ordered_with_borrow(scope, &[value], vector(ints()), true, |ns| {
                format!("::ac_graph_detail::checked_to_adjacency_list({})", ns[0])
            });
        }
        if name == "condensation_graph" {
            if !plain || !(1..=2).contains(&args.len()) {
                return Err(Diagnostic::new(
                    "condensation_graph(g[, ids または scc]) と書いてください",
                ));
            }
            return self.condensation(scope, args, protected);
        }
        if !plain || args.len() != 1 {
            let param = if matches!(name, ORDER | COLORS | GROUPS | IDS | COMPONENTS) {
                "グラフ"
            } else {
                "g"
            };
            return Err(Diagnostic::new(format!("{name}({param}) と書いてください")));
        }
        let value = self.graph_input(scope, &args[0], name, protected)?;
        let native = value.ty.name == "graph";
        let entry = graph::adjacency_item(&value.ty);
        let weighted = entry
            .as_ref()
            .is_some_and(|e| matches!(e.name.as_str(), "pair" | "tuple"));
        let weight = weight_arg(entry.as_ref())?;
        scope.effects.uses_graph = true;
        let convert = |s: &str, directed: bool| {
            format!("::ac_graph_detail::checked_to_graph{weight}({s}, {directed})")
        };
        if name == "connected_components" {
            return ordered_with_borrow(scope, &[value], Type::named(CC), true, |ns| {
                let g = if native {
                    ns[0].clone()
                } else {
                    convert(&ns[0], false)
                };
                format!("::ac_graph_detail::checked_connected_components({g})")
            });
        }
        if matches!(name, "topological_sort" | "bipartite_coloring") {
            let g = if native {
                value.code
            } else {
                convert(&value.code, name == "topological_sort")
            };
            return Ok(Value::new(
                format!("::ac_graph_detail::checked_{name}({g})"),
                Type::new("optional", vec![ints()]),
            ));
        }
        let field = if name == GROUPS { "groups" } else { "id" };
        let result = match name {
            COLORS | ORDER => Type::new("pair", vec![Type::named("bool"), ints()]),
            GROUPS => vector(ints()),
            _ => ints(),
        };
        if weighted {
            let g = convert(&value.code, true);
            let code = match name {
                IDS | GROUPS => format!("::strongly_connected_components({g}.native()).{field}"),
                COMPONENTS => format!("::connected_components({g}.native()).id"),
                COLORS => format!(
                    "([&]() {{ auto colors = ::bipartite_coloring({g}.native()); return std::pair{{colors.has_value(), std::move(colors).value_or(::vi{{}})}}; }}())"
                ),
                _ => format!("::ac_graph_detail::checked_topological_order({g})"),
            };
            return Ok(Value::new(code, result));
        }
        ordered_with_borrow(scope, &[value], result, true, |ns| {
            let g = &ns[0];
            if !native {
                unweighted(name, g, field)
            } else if matches!(name, IDS | GROUPS) {
                format!("::strongly_connected_components({g}.native()).{field}")
            } else {
                format!("::ac_graph_detail::checked_{name}({g})")
            }
        })
    }

    fn condensation(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let first = &args[0];
        let g = if matches!(first.kind, E::Array) {
            self.graph_input(scope, first, "condensation_graph", protected)?
        } else {
            self.expr(scope, first, None, protected)?
        };
        if g.ty.name == SCC {
            if args.len() != 1 {
                return Err(Diagnostic::new(
                    "condensation_graph(成分結果) と書いてください",
                ));
            }
            scope.effects.uses_graph = true;
            return ordered_with_borrow(scope, &[g], Type::named("graph"), true, |ns| {
                format!("{}.condensation_graph()", ns[0])
            });
        }
        let native = g.ty.name == "graph";
        let entry = graph::adjacency_item(&g.ty);
        if !native && entry.is_none() {
            return Err(Diagnostic::new(
                "condensation_graph には graph または隣接リストを渡してください",
            )
            .at(first.site));
        }
        let convert = !native
            && (g.ty.name != "vec"
                || g.ty.args[0].name != "vec"
                || entry.as_ref().is_some_and(|e| !e.is_integer()));
        let weight = weight_arg(entry.as_ref())?;
        let mut values = vec![g];
        if let Some(arg) = args.get(1) {
            let mut guard = protected.clone();
            guard.extend(values[0].origins.iter().cloned());
            let hint = empty_array(arg).then(|| vector(Type::named("i64")));
            let ids = self.expr(scope, arg, hint.as_ref(), &guard)?;
            if ids.ty.name == SCC {
                if !native {
                    return Err(
                        Diagnostic::new("成分結果と一緒に graph を渡してください").at(first.site)
                    );
                }
                scope.effects.uses_graph = true;
                values.push(ids);
                return ordered_with_borrow(scope, &values, Type::named("graph"), true, |ns| {
                    format!(
                        "::ac_graph_detail::checked_condensation_graph({}, {})",
                        ns[0], ns[1]
                    )
                });
            }
            if ids.ty.name != "vec" || !ids.ty.args[0].is_integer() {
                return Err(
                    Diagnostic::new("成分IDの整数配列か強連結成分の結果を渡してください")
                        .at(arg.site),
                );
            }
            values.push(ids);
        }
        scope.effects.uses_graph = true;
        let invoke = |ns: &[String]| {
            let g = if native {
                format!("{}.native()", ns[0])
            } else if convert {
                format!(
                    "::ac_graph_detail::checked_to_graph{weight}({}, true).native()",
                    ns[0]
                )
            } else {
                ns[0].clone()
            };
            let rest = ns.get(1).map(|s| format!(", {s}")).unwrap_or_default();
            format!("::ac_graph_detail::checked_condensation_graph({g}{rest})")
        };
        if convert && values.len() == 1 {
            return Ok(Value::new(
                invoke(std::slice::from_ref(&values[0].code)),
                vector(ints()),
            ));
        }
        ordered_with_borrow(scope, &values, vector(ints()), true, invoke)
    }

    pub(super) fn component_same(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        plain: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some((first, args)) = node.args.split_first() else {
            return Err(unsupported("same"));
        };
        let owner = self.expr(scope, first, None, protected)?;
        if !graph::component(&owner.ty.name) {
            return Err(unsupported("same"));
        }
        if args.len() != 2 || !plain {
            return Err(Diagnostic::new(format!(
                "{} の same の引数を確認してください",
                owner.ty
            )));
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins);
        let vertices = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        if vertices.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new("成分の頂点番号は整数にしてください"));
        }
        let recv = scope.fresh("components");
        let call = snapshots(scope, &vertices, Type::named("bool"), |ns| {
            let indices=ns.iter().zip(&vertices).map(|(n,v)|{
                if matches!(v.ty.name.as_str(),"i32"|"i64") {n.clone()}
                else {format!("::kuma_rt::checked_vector_index({n}, {recv}.id.size(), false, \"components: invalid vertex\")")}
            }).collect::<Vec<_>>();
            format!("{recv}.same({})", indices.join(", "))
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {recv} = {}; return {}; }}())",
                owner.code, call.code
            ),
            call.ty,
        ))
    }
}
