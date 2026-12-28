//! Negative-cost shortest paths retain exact sums alongside connectivity.
//! The generated constructors are emitted once per translation unit.
use super::super::dictionary::ordered_keys;
use super::{
    BELLMAN, BTreeSet, Checker, Diagnostic, Expr, FLOYD, LCA, Result, Scope, Type, Value, cost,
    cpp, edge_cost, graph, guarded, ordered_with_borrow, ordinary, snapshot, vector,
};
use crate::infer::Context;

pub(super) fn handles(name: &str, receiver: Option<&str>) -> bool {
    matches!(
        receiver,
        Some(BELLMAN | FLOYD | "bellman_ford" | "floyd_warshall")
    ) && matches!(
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
    )
}

pub(super) fn distance(weight: &Type) -> Type {
    match weight.name.as_str() {
        "u64" => Type::named("i128"),
        "f64" | "ld" | "i128" | "u128" => weight.clone(),
        _ => Type::named("i64"),
    }
}

pub(super) fn sum(ty: &Type) -> Result<String> {
    let sum = if matches!(ty.name.as_str(), "i128" | "u128") {
        "ExactInt128Sum"
    } else {
        "ExactBinaryFloatSum"
    };
    Ok(format!("::ac_detail::algorithm::{sum}<{}>", cpp(ty)?))
}

pub(super) fn field(owner: &Value, method: &str, ty: &Type) -> Result<String> {
    let source = &owner.code;
    let distance = &owner.ty.args[0];
    let field = cpp(ty)?;
    Ok(match owner.ty.name.as_str() {
        FLOYD => format!(
            "([&]() {{ const auto& matrix = ({source}).second; {field} out; out.reserve(matrix.size()); \
        for (const auto& row : matrix) {{ auto& target = out.emplace_back(); target.reserve(row.size()); \
        for (const auto& cell : row) if (cell.first == 1) \
        target.emplace_back(true, cell.second.value(\"floyd_warshall: distance does not fit in {distance}\")); \
        else target.emplace_back(false, 0); }} return out; }}())"
        ),
        BELLMAN if method == "distances" => format!(
            "([&]() {{ const auto& result = {source}; {field} out; out.reserve(result.second.size()); \
        for (int v = 0; v < result.first.size(); ++v) {{ if (!result.first.well_defined(v)) out.emplace_back(false, 0); \
        else out.emplace_back(true, result.second[v]->value(\"bellman_ford: distance does not fit in {distance}\")); }} return out; }}())"
        ),
        LCA if method == "root_distances" => format!(
            "([&]() {{ const auto& table = ({source}).second; {field} out; out.reserve(table.size()); \
        for (const auto& sum : table) out.push_back(sum.value(\"lowest_common_ancestor: distance does not fit in {distance}\")); return out; }}())"
        ),
        _ => format!("({source}).first.{method}()"),
    })
}

struct Paths {
    all: bool,
    distance: Type,
    pair_cpp: String,
}

impl Paths {
    fn new(all: bool, distance: Type) -> Result<Self> {
        let pair_cpp = cpp(&Type::new(
            "pair",
            vec![Type::named("bool"), distance.clone()],
        ))?;
        Ok(Self {
            all,
            distance,
            pair_cpp,
        })
    }
    fn exact(&self) -> bool {
        self.distance.name != "i64"
    }
    fn query(&self, name: &str, ns: &[String], wide: &[bool]) -> String {
        let recv = &ns[0];
        let pair = &self.pair_cpp;
        let distance = &self.distance;
        if self.exact() && self.all {
            if name == "size" {
                return format!("static_cast<int>({recv}.second.size())");
            }
            if name == "has_negative_cycle" {
                return format!("{recv}.first");
            }
            let action = match name {
                "distance" => format!(
                    "return cell.first == 1 ? {pair}{{true, cell.second.value(\"floyd_warshall: distance does not fit in {distance}\")}} : {pair}{{false, 0}};"
                ),
                "reachable" => "return cell.first != 0;".into(),
                "negative" => "return cell.first < 0;".into(),
                _ => "return cell.first > 0;".into(),
            };
            return format!(
                "([&]() {{ const auto n = static_cast<int>({recv}.second.size()); \
            const auto i = ::ac_graph_detail::checked_distance_vertex({}, n); \
            const auto j = ::ac_graph_detail::checked_distance_vertex({}, n); \
            const auto& cell = {recv}.second[i][j]; {action} }}())",
                ns[1], ns[2]
            );
        }
        let storage = if self.exact() {
            format!("{recv}.first")
        } else {
            recv.clone()
        };
        let indices = ns[1..]
            .iter()
            .zip(wide)
            .map(|(name, wide)| {
                if *wide {
                    format!("::ac_graph_detail::checked_distance_vertex({name}, {storage}.size())")
                } else {
                    name.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        if self.exact() && name == "distance" {
            return format!(
                "([&]() -> {pair} {{ const auto vertex = {indices}; if (!{storage}.well_defined(vertex)) return {{false, 0}}; \
                return {{true, {recv}.second[vertex]->value(\"bellman_ford: distance does not fit in {distance}\")}}; }}())"
            );
        }
        format!("{storage}.{name}({indices})")
    }
    fn limit(&self, scope: &mut Scope, call: &str, limit: &str, sum: &str) -> String {
        let paths = scope.fresh("paths");
        let positive = format!(
            "if ({limit} <= 0) throw std::invalid_argument(\"shortest_path: inf must be positive\"); auto {paths} = {call}; "
        );
        let overflow = "throw std::overflow_error(\"shortest_path: a finite distance is outside (-inf, inf)\");";
        if matches!(self.distance.name.as_str(), "i128" | "u128") {
            let mut outside = format!("!(distance - {sum}({limit})).is_negative()");
            if self.distance.name == "i128" {
                outside += &format!(" || !({sum}(-{limit}) - distance).is_negative()");
            }
            let iteration = if self.all {
                format!(
                    "for (const auto& row : {paths}.second) for (const auto& cell : row) {{ if (cell.first != 1) continue; const auto& distance = cell.second; "
                )
            } else {
                format!(
                    "for (int v = 0; v < {paths}.first.size(); ++v) {{ if (!{paths}.first.well_defined(v)) continue; const auto& distance = *{paths}.second[v]; "
                )
            };
            return format!(
                "([&]() {{ {positive}{iteration}if ({outside}) {overflow} }} return {paths}; }}())"
            );
        }
        // Keep the same bindings as a size() followed by distance(v) or
        // distance(u, v), including their order in compact-name mode.
        let mut nested = |method: &str, args: &[&str]| {
            let ns: Vec<_> = (0..=args.len()).map(|_| scope.fresh("tmp")).collect();
            let mut body = format!("([&]() {{ auto&& {} = {paths}; ", ns[0]);
            for (value, bound) in ns[1..].iter().zip(args) {
                body += &format!("auto&& {value} = static_cast<long long>({bound}); ");
            }
            format!(
                "{body}return {}; }}())",
                self.query(method, &ns, &[false, false])
            )
        };
        let size = nested("size", &[]);
        let query = nested("distance", if self.all { &["u", "v"] } else { &["v"] });
        let both = if self.all {
            "for (int u = 0; u < n; ++u) "
        } else {
            ""
        };
        let finite = if self.exact() {
            format!(
                "if (!std::isfinite({limit})) throw std::invalid_argument(\"shortest_path: inf must be finite\"); "
            )
        } else {
            String::new()
        };
        format!(
            "([&]() {{ {finite}{positive}const int n = {size}; {both}for (int v = 0; v < n; ++v) {{ const auto [defined, distance] = {query}; \
            if (defined && !(distance > -{limit} && distance < {limit})) {overflow} }} return {paths}; }}())"
        )
    }
}

impl Checker<'_> {
    pub(super) fn negative_query(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        plain: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        // size() tries five earlier receiver overloads. A generated
        // constructor is shared across all six visits to the source.
        let probes = if name == "size" { 5 } else { 0 };
        let owner = self.receiver_with_probes(scope, node, &args[0], protected, probes)?;
        let all = owner.ty.name == FLOYD;
        let expected = match name {
            "size" => Some(0),
            "has_negative_cycle" if all => Some(0),
            "reachable" | "negative" | "distance" | "well_defined" => Some(if all { 2 } else { 1 }),
            "parent" | "parent_edge" | "path_to" | "edge_path_to" if !all => Some(1),
            _ => None,
        };
        if !plain || expected != Some(args.len() - 1) {
            return Err(Diagnostic::new(format!(
                "{} の {name} の引数を確認してください",
                owner.ty
            )));
        }
        let guard = guarded(protected, &owner);
        let bounds = args[1..]
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guard))
            .collect::<Result<Vec<_>>>()?;
        if !bounds.iter().all(|v| v.ty.is_integer()) {
            return Err(Diagnostic::new("最短路の頂点は整数にしてください"));
        }
        let paths = Paths::new(all, cost(&owner.ty))?;
        let ty = match name {
            "size" | "parent" | "parent_edge" => Type::named("i32"),
            "path_to" | "edge_path_to" => vector(Type::named("i32")),
            "distance" => Type::new("pair", vec![Type::named("bool"), paths.distance.clone()]),
            _ => Type::named("bool"),
        };
        let wide: Vec<_> = bounds.iter().map(|v| !ordinary(&v.ty)).collect();
        let mut values = vec![owner];
        for v in bounds {
            values.push(snapshot(v)?);
        }
        ordered_with_borrow(scope, &values, ty, true, |ns| paths.query(name, ns, &wide))
    }

    pub(super) fn negative_paths(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        plain: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let all = name == "floyd_warshall";
        let required = if all { 1 } else { 2 };
        if !plain || !(required..=required + 1).contains(&args.len()) {
            return Err(Diagnostic::new(format!(
                "{name} のグラフと始点を確認してください"
            )));
        }
        let g = self.graph_input(scope, &args[0], name, protected)?;
        let entry = graph::adjacency_item(&g.ty);
        let weight = if g.ty.name == "graph" {
            cost(&g.ty)
        } else {
            entry
                .as_ref()
                .and_then(edge_cost)
                .cloned()
                .unwrap_or_else(|| Type::named("i64"))
        };
        let paths = Paths::new(all, distance(&weight))?;
        let direct = g.ty.name == "vec"
            && g.ty.args[0].name == "vec"
            && entry.as_ref().is_some_and(|ty| ty.name == "pair");
        let guard = guarded(protected, &g);
        let mut values = vec![g];
        if !all {
            let origin = self.expr(scope, &args[1], None, &guard)?;
            if !origin.ty.is_integer() {
                return Err(Diagnostic::new("bellman_ford の始点は整数にしてください"));
            }
            values.push(snapshot(origin)?);
        }
        let mut result = Type::named(if all { FLOYD } else { BELLMAN });
        let mut sum_cpp = String::new();
        let target = if paths.exact() {
            result.args.push(paths.distance.clone());
            let helper = if all {
                self.helper(scope, node.site, "exact_floyd", "exact_floyd", exact_floyd)
            } else {
                self.helper(
                    scope,
                    node.site,
                    "exact_bellman",
                    "exact_bellman",
                    exact_bellman,
                )
            };
            sum_cpp = sum(&paths.distance)?;
            format!("{helper}<{sum_cpp}>")
        } else {
            cpp(&result)?
        };
        scope.effects.annotation(&result);
        if let Some(limit) = args.get(required) {
            let value = self
                .expr(scope, limit, None, &guard)?
                .convert(&paths.distance, Context::Implicit)
                .map_err(|e| e.at(limit.site))?;
            values.push(snapshot(value)?);
        }
        let weight_cpp = cpp(&weight)?;
        ordered_keys(scope, &values, result, true, |scope, ns| {
            let mut params = ns[..required].to_vec();
            if paths.exact() {
                if entry.is_some() {
                    params[0] = format!(
                        "::ac_graph_detail::checked_to_graph<{weight_cpp}>({}, true)",
                        ns[0]
                    );
                }
            } else if entry.is_none() {
                params[0].push_str(".native()");
            } else if !direct {
                params[0] = format!(
                    "::ac_graph_detail::checked_to_graph({}, true).native()",
                    ns[0]
                );
            }
            let call = format!("{target}({})", params.join(", "));
            if let Some(limit) = ns.get(required) {
                paths.limit(scope, &call, limit, &sum_cpp)
            } else {
                call
            }
        })
    }
}

fn exact_bellman(name: &str) -> String {
    format!(
        r#"template<class Sum, class Cost>
static auto {name}(
        const ::ac_graph_detail::CheckedGraphAs<Cost>& graph, auto source) {{
    const auto& g = graph.native();
    const int start = ::ac_graph_detail::checked_distance_vertex(source, g.n, "bellman_ford: invalid source");
    BellmanFordResult<i128> paths{{std::vector<i128>(g.n, 1), vi(g.n, -1), vi(g.n, -1), vb(g.n), 1}};
    std::vector<std::optional<Sum>> dist(g.n);
    dist[start].emplace();
    const auto improves = [](const Sum& next, const std::optional<Sum>& current) {{
        return !current || (next - *current).is_negative();
    }};
    for (int pass = 1; pass < g.n; ++pass) {{
        const auto previous = dist;
        bool changed = false;
        for (int v = 0; v < g.n; ++v) {{
            if (!previous[v]) continue;
            for (const auto& edge : g[v]) {{
                auto next = *previous[v];
                next += edge.cost;
                if (!improves(next, dist[edge.to])) continue;
                dist[edge.to] = next;
                paths.parent[edge.to] = v;
                paths.parent_edge[edge.to] = edge.id;
                changed = true;
            }}
        }}
        if (!changed) break;
    }}
    std::queue<int> pending;
    const auto mark = [&](int v) {{
        if (paths.negative[v]) return;
        paths.negative[v] = true;
        pending.push(v);
    }};
    for (int v = 0; v < g.n; ++v) {{
        if (!dist[v]) continue;
        paths.dist[v] = 0;
        for (const auto& edge : g[v]) {{
            auto next = *dist[v];
            next += edge.cost;
            if (improves(next, dist[edge.to])) mark(edge.to);
        }}
    }}
    while (!pending.empty()) {{
        const int v = pending.front();
        pending.pop();
        for (const auto& edge : g[v]) mark(edge.to);
    }}
    return std::pair{{::CheckedBellmanFord(std::move(paths)), std::move(dist)}};
}}"#
    )
}

fn exact_floyd(name: &str) -> String {
    format!(
        r#"template<class Sum, class Cost>
static auto {name}(const ::ac_graph_detail::CheckedGraphAs<Cost>& graph) {{
    using Cell = std::pair<signed char, Sum>;
    const auto& g = graph.native();
    const int n = g.n;
    // Cell states: 0 unreachable, 1 finite, -1 affected by a negative cycle.
    std::vector<std::vector<Cell>> dist(n, std::vector<Cell>(n));
    std::vector<vb> reach(n, vb(n));
    const auto relax = [](Cell& cell, const Sum& candidate) {{
        if (!cell.first || (candidate - cell.second).is_negative()) cell = {{1, candidate}};
    }};
    for (int u = 0; u < n; ++u) {{
        dist[u][u].first = reach[u][u] = true;
        for (const auto& edge : g[u]) {{
            reach[u][edge.to] = true;
            relax(dist[u][edge.to], Sum(edge.cost));
        }}
    }}
    vi negative;
    for (int k = 0; k < n; ++k) {{
        // A negative diagonal would introduce a negative cycle into the
        // allowed intermediate vertices. Keep it only for reachability.
        const bool skip = dist[k][k].second.is_negative();
        if (skip) negative.push_back(k);
        for (int u = 0; u < n; ++u) {{
            if (reach[u][k])
                for (int v = 0; v < n; ++v)
                    if (reach[k][v]) reach[u][v] = true;
            if (skip || !dist[u][k].first) continue;
            for (int v = 0; v < n; ++v) {{
                if (!dist[k][v].first) continue;
                auto candidate = dist[u][k].second;
                candidate += dist[k][v].second;
                relax(dist[u][v], candidate);
            }}
        }}
    }}
    for (const int k : negative)
        for (int u = 0; u < n; ++u) {{
            if (!reach[u][k]) continue;
            for (int v = 0; v < n; ++v)
                if (reach[k][v]) dist[u][v].first = -1;
        }}
    return std::pair{{!negative.empty(), std::move(dist)}};
}}"#
    )
}

pub(super) fn exact_ancestor(name: &str) -> String {
    format!(
        r#"template<class Sum, class Cost>
static auto {name}(const ::ac_graph_detail::CheckedGraphAs<Cost>& tree, long long root) {{
    const auto& native = ::ac_graph_detail::checked_native_tree(tree, root, "lowest_common_ancestor");
    const int origin = static_cast<int>(root);
    const auto info = ::tree_info(native, origin);
    std::vector<Cost> weight(native.n);
    for (const auto& e : native.edges)
        weight[info.parent[e.to] == e.from ? e.to : e.from] = e.cost;
    std::vector<Sum> sums(native.n);
    for (const int v : info.order) {{
        const int p = info.parent[v];
        if (p < 0) continue;
        sums[v] = sums[p];
        sums[v] += weight[v];
    }}
    return std::pair{{::CheckedLowestCommonAncestor(::to_adjacency_list(native), origin), std::move(sums)}};
}}"#
    )
}
