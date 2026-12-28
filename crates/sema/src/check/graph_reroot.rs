//! Typed rerooting callbacks and the adjacency adapter used by v2.
//! Keep graph, identity and root in source order. The adapter is shared by
//! weighted and unweighted specializations in the same translation unit.
use super::{
    Checker, HeaderFeature, Result,
    dispatch_graph::guarded,
    graph::{adjacency_item, cpp, vector, weight},
    records::Records,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(_scope: &Scope, node: &Expr<'_>) -> bool {
    match node.kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => {
            name == "rerooting" || method && name == "to_string"
        }
        _ => false,
    }
}

// Optional and nested associative keys are excluded by the equality checker.
// The scalar and product states of lazy segment trees are a subset here.
fn valid_state(records: &Records<'_>, ty: &Type, key: bool) -> bool {
    if let Some(record) = ty.name.strip_prefix("record:") {
        return records
            .get(record)
            .is_ok_and(|r| r.fields.iter().all(|f| valid_state(records, &f.ty, key)));
    }
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("char" | "bool" | "string", _) => true,
        ("array" | "deque" | "list", [first, ..]) if !key => valid_state(records, first, false),
        ("tuple" | "pair" | "vec", elements) => {
            !elements.is_empty() && elements.iter().all(|t| valid_state(records, t, key))
        }
        ("set", [element]) if !key => valid_state(records, element, true),
        ("dict", [k, v]) if !key => valid_state(records, k, true) && valid_state(records, v, false),
        _ => ty.is_numeric() || !key && ty.is_modint(),
    }
}

// Match lazy_segment_moduli's non-collection mode. Preserve declaration order
// and issue one lock per modulus even for repeated record or tuple fields.
fn moduli(records: &Records<'_>, ty: &Type, locks: &mut Vec<Type>) -> Result<()> {
    if let Some(record) = ty.name.strip_prefix("record:") {
        for field in &records.get(record)?.fields {
            moduli(records, &field.ty, locks)?;
        }
    } else if matches!(ty.name.as_str(), "pair" | "tuple") {
        for t in &ty.args {
            moduli(records, t, locks)?;
        }
    } else if ty.name == "dynamic_modint" && !locks.contains(ty) {
        locks.push(ty.clone());
    }
    Ok(())
}

fn callback_guards(
    scope: &mut Scope,
    records: &Records<'_>,
    state: &Type,
    identity: &str,
    callbacks: &mut [String],
) -> Result<String> {
    let mut locks = vec![];
    moduli(records, state, &mut locks)?;
    if locks.is_empty() {
        return Ok(String::new());
    }
    let mut setup = format!("::kuma_rt::validate_current_modints({identity}); ");
    for mint in locks {
        let lock = scope.fresh("rerooting_modulus");
        setup.push_str(&format!(
            "{}::ModulusLock {lock}(\"rerooting\"); ",
            cpp(&mint)?
        ));
    }
    for code in callbacks {
        let bound = scope.fresh("rerooting_callback");
        setup.push_str(&format!("const auto {bound} = {code}; "));
        *code = format!(
            "[&]<class... Args>(Args&&... args) requires std::invocable<decltype({bound})&, Args...> {{ auto result = {bound}(std::forward<Args>(args)...); ::kuma_rt::validate_current_modints(result); return result; }}"
        );
    }
    Ok(setup)
}

fn tree_root(value: Value) -> Result<Value> {
    if !value.ty.is_integer() {
        return Err(Diagnostic::new("rerooting の根は整数にしてください"));
    }
    if matches!(value.ty.name.as_str(), "i32" | "i64") {
        return Ok(value);
    }
    Ok(Value::new(
        format!(
            "static_cast<int>(::kuma_rt::checked_vector_index({}, std::numeric_limits<int>::max(), false, \"rerooting: root out of range\"))",
            value.code
        ),
        Type::named("i32"),
    ))
}

impl Checker<'_> {
    pub(super) fn graph_reroot(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, plain) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.is_empty()),
            E::KeywordCall { name, .. } => (*name, false),
            _ => return Err(unsupported("rerooting")),
        };
        let args = &node.args;
        if name == "to_string" {
            let source = args.first().ok_or_else(|| unsupported(name))?;
            let value = self.expr(scope, source, None, protected)?;
            value.ty.owned(false)?;
            if matches!(node.kind, E::KeywordCall { .. }) {
                return Err(Diagnostic::new(
                    "to_string の引数は位置指定で渡してください",
                ));
            }
            if !value.ty.is_number() {
                return Err(
                    Diagnostic::new(format!("{} には to_string を使えません", value.ty))
                        .with_code("KUMA_API"),
                );
            }
            if args.len() != 1 {
                return Err(Diagnostic::new("to_string の引数の数を確認してください"));
            }
            return ordered(scope, &[value], Type::named("string"), |ns| {
                format!("std::to_string({})", ns[0])
            });
        }
        if !plain || !matches!(args.len(), 5 | 6) {
            return Err(Diagnostic::new(
                "rerooting(木, 単位元, merge, lift, finish[, 根]) と書いてください",
            ));
        }
        let graph = self.graph_input(scope, &args[0], name, protected)?;
        let native = graph.ty.name == "graph";
        let entry = adjacency_item(&graph.ty);
        let cost = entry.as_ref().and_then(|t| t.args.get(1));
        let weighted = cost.is_some();
        let weight = if native {
            weight(&graph.ty)
        } else {
            cost.filter(|t| !matches!(t.name.as_str(), "i32" | "i64"))
                .cloned()
                .unwrap_or_else(|| Type::named("i64"))
        };
        let guard = guarded(protected, &graph);
        let identity = self.expr(scope, &args[1], None, &guard)?;
        let state = &identity.ty;
        if !valid_state(&self.records, state, false) {
            return Err(Diagnostic::new(
                "rerooting の状態には数値・文字列などの対応する所有値を使ってください",
            )
            .at(args[1].site));
        }
        let mut callbacks = Vec::with_capacity(3);
        let mut detailed = false;
        let int = Type::named("i32");
        for (label, arg) in ["merge", "lift", "finish"].into_iter().zip(&args[2..5]) {
            let value = self.expr(scope, arg, None, &guard)?;
            if value.ty.name != "function" {
                return Err(Diagnostic::new(format!(
                    "rerooting の {label} には関数を渡してください"
                ))
                .at(arg.site));
            }
            let closure = if self.is_local_arrow(scope, arg) {
                Some(self.local_value(scope, arg, &value)?)
            } else {
                None
            };
            let mut params = vec![state.clone()];
            let mut edge = None;
            match label {
                "merge" => params.push(state.clone()),
                "finish" => params.push(int.clone()),
                _ => {
                    let arity = if let Some(c) = &closure {
                        c.node
                            .arrow()
                            .ok_or_else(|| unsupported("rerooting lift"))?
                            .len()
                    } else if let E::Name(n) = arg.kind {
                        let alias = scope
                            .find(n)
                            .and_then(|s| self.closures.named.get(&s.code))
                            .copied()
                            .unwrap_or(n);
                        self.functions
                            .get(alias)
                            .ok_or_else(|| unsupported(alias).at(arg.site))?
                            .signature
                            .params
                            .len()
                    } else {
                        return Err(unsupported("rerooting lift").at(arg.site));
                    };
                    detailed = matches!(arity, 2 | 5);
                    let fields = vec![int.clone(), int.clone(), weight.clone(), int.clone()];
                    match arity {
                        2 => {
                            let tuple = Type::new("tuple", fields);
                            params.push(tuple.clone());
                            edge = Some(tuple);
                        }
                        5 => params.extend(fields),
                        _ => params.extend([int.clone(), int.clone()]),
                    }
                }
            }
            let (mut code, result) = if let Some(c) = closure {
                self.apply_callback(scope, &c, &params, &guard, Some(0))?
            } else {
                self.named_callback(scope, arg, &params)?
            };
            if &result != state {
                return Err(Diagnostic::new(format!(
                    "rerooting の {label} は単位元と同じ型 {state} を返してください"
                ))
                .at(arg.site));
            }
            if let Some(tuple) = edge {
                code = format!(
                    "[lift = {code}](const {}& value, int from, int to, {} cost, int id) {{ return lift(value, {}{{from, to, cost, id}}); }}",
                    cpp(state)?,
                    cpp(&weight)?,
                    cpp(&tuple)?
                );
            }
            callbacks.push(code);
        }
        let root = if let Some(arg) = args.get(5) {
            tree_root(self.expr(scope, arg, None, &guard)?)?
        } else {
            Value::new("0", int)
        };
        scope
            .effects
            .header_features
            .insert(HeaderFeature::Rerooting);
        let tree = scope.fresh("tree");
        let id = scope.fresh("identity");
        let r = scope.fresh("root");
        let setup = callback_guards(scope, &self.records, state, &id, &mut callbacks)?;
        let target = if !native
            && (weighted || detailed || graph.ty.name != "vec" || graph.ty.args[0].name != "vec")
        {
            let adapter = self.helper(
                scope,
                node.site,
                "rerooting_adjacency",
                "rerooting_adjacency",
                adjacency_helper,
            );
            format!("{adapter}<{weighted}, {}>", cpp(&weight)?)
        } else {
            "::ac_graph_detail::checked_rerooting".to_owned()
        };
        let code = format!(
            "([&]() {{ const auto& {tree} = {}; {} {id} = {}; {} {r} = {}; {setup}return {target}({tree}, std::move({id}), {}, {r}); }}())",
            graph.code,
            cpp(state)?,
            identity.code,
            cpp(&root.ty)?,
            root.code,
            callbacks.join(", ")
        );
        Ok(Value::new(code, vector(identity.ty)))
    }
}

// The v2 converter emits this standalone C++ template once, before any
// function that needs it. Keep its exception order and text byte-compatible.
fn adjacency_helper(name: &str) -> String {
    format!(
        r#"template<bool Weighted, class Cost, class Rows,
         class State, class Merge, class Lift, class Finish>
static auto {name}(const Rows& input,
        State identity, Merge merge, Lift lift, Finish finish, long long root) {{
    if (input.empty() || input.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("rerooting: invalid vertex count");
    if (root < 0 || root >= static_cast<long long>(input.size()))
        throw std::out_of_range("rerooting: root out of range");
    const auto endpoint = [](const auto& item) {{
        if constexpr (Weighted) return std::get<0>(item);
        else return item;
    }};
    using Vertex = decltype(endpoint(*std::begin(*std::begin(input))));
    std::vector<std::vector<Vertex>> endpoints(input.size());
    std::size_t vertex = 0;
    for (const auto& row : input) {{
        auto& targets = endpoints[vertex++];
        targets.reserve(row.size());
        for (const auto& item : row) targets.push_back(endpoint(item));
    }}
    auto tree = ::ac_graph_detail::checked_adjacency_tree<Vertex, Cost>(endpoints, root, "rerooting", true);
    if constexpr (Weighted) {{
        int v = 0;
        for (const auto& source : input) {{
            auto edge = tree[v].begin();
            for (const auto& item : source) {{
                const Cost weight = std::get<1>(item);
                if constexpr (std::is_floating_point_v<Cost>) {{
                    if (!std::isfinite(weight)) throw std::invalid_argument("rerooting: expected finite edge weight");
                }}
                // The tree builder assigns contiguous IDs, with the lower endpoint first.
                auto& stored = tree.edges[edge->id].cost;
                if (v < edge->to) stored = weight;
                else if (weight != stored)
                    throw std::invalid_argument("rerooting: reverse edge weights must match");
                edge->cost = stored;
                ++edge;
            }}
            ++v;
        }}
    }}
    auto send = [&](const State& state, const auto& edge) {{
        if constexpr (std::is_invocable_v<Lift&, const State&, int, int, Cost, int>)
            return std::invoke(lift, state, edge.from, edge.to, edge.cost, edge.id);
        else
            return std::invoke(lift, state, edge.from, edge.to);
    }};
    return ::rerooting(tree, std::move(identity), std::move(merge), send,
                       std::move(finish), static_cast<int>(root));
}}"#
    )
}
