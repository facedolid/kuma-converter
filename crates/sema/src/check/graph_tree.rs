//! Rooted-tree metadata and diameter. Keep the simple tree overloads where
//! possible, and use the checked graph adapter for weighted or non-vector rows.
use super::{
    Checker, HeaderFeature, Result,
    dispatch_graph::{guarded, weighted_empty},
    graph::{adjacency_item, cpp, vector, weight},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(_scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, .. } | E::KeywordCall { name, .. } | E::TypedOptions { name, .. }) =
        node.kind
    else {
        return false;
    };
    matches!(name, "tree_info" | "tree_diameter")
}

// Generated once, even if the program requests several distance types.
// Non-negative edge costs are checked before accumulation and the final
// result is checked for overflow at its original distance width.
fn diameter_builder(name: &str) -> String {
    format!(
        r#"template<class Distance, class Cost>
static ::TreeDiameterResult<Distance> {name}(
        const ::ac_graph_detail::CheckedGraphAs<Cost>& tree, const char* overflow) {{
    const auto& native = ::ac_graph_detail::checked_native_tree(tree, 0, "tree_diameter");
    for (const auto& edge : native.edges)
        if (edge.cost < 0) throw std::invalid_argument("tree_diameter: negative edge weight");
    if constexpr (std::floating_point<Distance>) {{
        auto result = ::tree_diameter(native);
        if (!std::isfinite(result.distance)) throw std::overflow_error(overflow);
        return result;
    }} else {{
        using Sum = ::ac_detail::algorithm::ExactInt128Sum<Distance>;
        auto result = ::ac_graph_detail::tree_diameter_with_distance<Sum>(native);
        return {{result.from, result.to, result.distance.value(overflow), std::move(result.path)}};
    }}
}}"#
    )
}

fn tree_root(value: Value) -> Result<Value> {
    if !value.ty.is_integer() {
        return Err(Diagnostic::new("tree_info の根は整数にしてください"));
    }
    if matches!(value.ty.name.as_str(), "i32" | "i64") {
        return Ok(value);
    }
    Ok(Value::new(
        format!(
            "static_cast<int>(::kuma_rt::checked_vector_index({}, std::numeric_limits<int>::max(), false, \"tree_info: root out of range\"))",
            value.code
        ),
        Type::named("i32"),
    ))
}

impl Checker<'_> {
    pub(super) fn graph_tree(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, valid, kwargs) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.is_empty(), &[][..]),
            E::KeywordCall { name, keywords, .. } => (*name, true, keywords.as_slice()),
            E::TypedOptions { name, .. } => (*name, false, &[][..]),
            _ => return Err(unsupported("tree query")),
        };
        let diameter = name == "tree_diameter";
        let args = &node.args;
        if !valid
            || args.is_empty()
            || args.len() + kwargs.len() > if diameter { 1 } else { 2 }
            || kwargs.iter().any(|(key, _)| *key != "root")
        {
            return Err(Diagnostic::new(format!(
                "{name}(tree[, root]) と書いてください"
            )));
        }
        let arg = &args[0];
        let default = weighted_empty(arg).then(|| vector(vector(Type::named("i64"))));
        let tree = self.expr(scope, arg, default.as_ref(), protected)?;
        let entry = adjacency_item(&tree.ty);
        let native = tree.ty.name == "graph";
        if !native && entry.is_none() {
            return Err(Diagnostic::new(format!(
                "{name} の木には graph または隣接リストを渡してください"
            ))
            .at(arg.site));
        }
        scope
            .effects
            .header_features
            .insert(HeaderFeature::TreeQueries);
        let cost = if native {
            weight(&tree.ty)
        } else {
            entry
                .as_ref()
                .and_then(|item| item.args.get(1))
                .cloned()
                .unwrap_or_else(|| Type::named("i64"))
        };
        let weight = if matches!(cost.name.as_str(), "i32" | "i64") {
            String::new()
        } else {
            format!("<{}>", cpp(&cost)?)
        };
        let convert = !native
            && (!weight.is_empty()
                || tree.ty.name != "vec"
                || tree.ty.args[0].name != "vec"
                || entry.is_some_and(|item| item.name == "tuple"));
        let source = |code: &str| {
            if convert {
                format!("::ac_graph_detail::checked_to_graph{weight}({code}, false)")
            } else {
                code.to_owned()
            }
        };
        if diameter {
            let distance = match cost.name.as_str() {
                "u64" => Type::named("i128"),
                "i128" | "u128" | "f64" | "ld" => cost,
                _ => {
                    return Ok(Value::new(
                        format!(
                            "::ac_graph_detail::checked_tree_diameter({})",
                            source(&tree.code)
                        ),
                        Type::named("tree_diameter_result"),
                    ));
                }
            };
            let helper = self.helper(
                scope,
                node.site,
                "typed_diameter",
                "typed_diameter",
                diameter_builder,
            );
            let call = format!(
                "{helper}<{}>({}, \"tree_diameter: distance does not fit in {distance}\")",
                cpp(&distance)?,
                source(&tree.code)
            );
            return Ok(Value::new(
                call,
                Type::new("tree_diameter_result", vec![distance]),
            ));
        }
        let root = if let Some(arg) = args.get(1).or_else(|| kwargs.first().map(|(_, arg)| arg)) {
            tree_root(self.expr(scope, arg, None, &guarded(protected, &tree))?)?
        } else {
            Value::new("0", Type::named("i32"))
        };
        ordered_with_borrow(scope, &[tree, root], Type::named("tree_info"), true, |ns| {
            format!(
                "::ac_graph_detail::checked_tree_info({}, {})",
                source(&ns[0]),
                ns[1]
            )
        })
    }
}
